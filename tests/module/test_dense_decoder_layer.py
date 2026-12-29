"""StandardDecoderLayer（GLM-5.2 DSA 注意力 + DenseMLP）多 micro-batch 行为测试。

TestStandardDecoderLayerMicroBatch
    test_batched_inputs_match_independent_forwards: 等长 micro-batch 的输出与梯度等价于独立调用。
"""

from copy import deepcopy

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.glm52 import DSAMLAConfig
from xtuner.v1.module import RMSNorm
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, StandardDecoderLayer


def _build_dense_dsa_layer() -> StandardDecoderLayer:
    attention = DSAMLAConfig(
        num_attention_heads=2,
        head_dim=2,
        kv_lora_rank=3,
        q_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=3,
        index_topk=4,
        index_head_dim=4,
        index_n_heads=2,
        indexer_types=["full"],
        sparse_mla_backend="torch",
        indexer_backend="torch",
    ).build(hidden_size=4, layer_type="full_attention", layer_idx=0)
    return StandardDecoderLayer(
        layer_idx=0,
        layer_type="full_attention",
        attention=attention,
        mlp=DenseMLPConfig(hidden_size=4, intermediate_size=8, hidden_act="silu").build(),
        input_layernorm=RMSNorm(4),
        post_attention_layernorm=RMSNorm(4),
    )


def _build_inputs() -> tuple[
    list[torch.Tensor],
    list[tuple[torch.Tensor, torch.Tensor]],
    list[SequenceContext],
]:
    hidden_states = [
        torch.randn(1, 4, 4, requires_grad=True),
        torch.randn(1, 4, 4, requires_grad=True),
    ]
    position_embeddings = [
        (torch.ones(1, 4, 2), torch.zeros(1, 4, 2)),
        (torch.ones(1, 4, 2), torch.zeros(1, 4, 2)),
    ]
    seq_ctx = [
        SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu"),
        SequenceContext.from_input_ids((torch.tensor([[5, 6, 7, 8]]),), device="cpu"),
    ]
    return hidden_states, position_embeddings, seq_ctx


class TestStandardDecoderLayerMicroBatch:
    """StandardDecoderLayer 微批列表输入与逐批独立前反向等价性测试。"""

    def test_batched_inputs_match_independent_forwards(self):
        # 验证一次多输入调用与逐 micro-batch 调用产生相同输出、输入梯度和参数梯度。
        torch.manual_seed(0)
        layer = _build_dense_dsa_layer()
        reference_layer = deepcopy(layer)
        hidden_states, position_embeddings, seq_ctx = _build_inputs()
        reference_hidden_states = [hidden.detach().clone().requires_grad_() for hidden in hidden_states]
        reference_seq_ctx = [
            SequenceContext.from_input_ids((ctx.input_ids.detach().clone(),), device="cpu")  # type: ignore[arg-type]
            for ctx in seq_ctx
        ]

        outputs = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
        )
        reference_outputs = [
            reference_layer(
                hidden,
                position_embeddings=position_embedding,
                seq_ctx=context,
            )
            for hidden, position_embedding, context in zip(
                reference_hidden_states,
                position_embeddings,
                reference_seq_ctx,
            )
        ]

        output_hidden = [o.hidden_states for o in outputs]
        output_ids = [o.layer_extra for o in outputs]
        reference_hidden = tuple(result.hidden_states for result in reference_outputs)
        reference_ids = tuple(result.layer_extra for result in reference_outputs)
        for output, reference_output in zip(output_hidden, reference_hidden):
            torch.testing.assert_close(output, reference_output)
        for dsa_topk_ids, reference_dsa_topk_ids in zip(output_ids, reference_ids):
            torch.testing.assert_close(dsa_topk_ids, reference_dsa_topk_ids)
            assert dsa_topk_ids.dtype == torch.int32

        sum(output.sum() for output in output_hidden).backward()
        sum(output.sum() for output in reference_hidden).backward()

        for hidden, reference_hidden in zip(hidden_states, reference_hidden_states):
            torch.testing.assert_close(hidden.grad, reference_hidden.grad)
        for parameter, reference_parameter in zip(layer.parameters(), reference_layer.parameters()):
            torch.testing.assert_close(parameter.grad, reference_parameter.grad)
