"""A Qwen3.5-architecture dense model runs with its default compile
configuration.

``TransformerBackbone.default_compile_cfg`` asks for ``fullgraph=True`` on ``StandardDecoderLayer`` sub-methods. With FLA >= 0.5.2
that graph used to break at ``l2norm_fwd`` / ``l2norm_bwd`` (``torch.compiler.disable``-ed by FLA's
``@dispatch``). Most other tests that build this model set ``compile_cfg=False``; this one keeps the
default so that the compile path itself is covered.
"""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model.qwen3_5.text_dense import Qwen3_5_VLTextDenseConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.utils.compile import is_compiled_function


class TestDenseDefaultCompile:
    @pytest.mark.gpu
    def test_dense_layers_compile_with_the_default_config(self):
        model = _config().build().cuda().to(torch.bfloat16)
        assert all(is_compiled_function(layer._forward_non_moe) for layer in model.layers.values())

        input_ids = torch.randint(0, 64, (1, 32), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((input_ids[:, :-1],))
        loss_config = CELossConfig(mode="eager")
        loss_ctx = loss_config.build(data={"shifted_labels": input_ids[:, 1:]}, sp_mesh=None)
        loss_ctx = loss_config.loss_ctx_cls.build_batches([loss_ctx])[0]

        output = model(seq_ctx, {"lm": loss_ctx})
        assert torch.isfinite(output.loss)
        output.loss.backward()
        assert any(parameter.grad is not None for parameter in model.parameters())


def _config():
    # No ``compile_cfg``: the default TransformerBackbone compile config.
    return Qwen3_5_VLTextDenseConfig(
        vocab_size=64,
        max_position_embeddings=512,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=128,
        intermediate_size=256,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(
            with_gate=True,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            qk_norm=True,
            rms_norm_eps=1e-6,
            rms_norm_type="zero_centered",
        ),
        linear_attention=GatedDeltaNetConfig(
            num_value_heads=4,
            num_key_heads=4,
            key_head_dim=16,
            value_head_dim=16,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ),
    )
