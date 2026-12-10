"""Dense-model MTP: the MTP loss equals a hand-written reference, gradients reach the MTP block, and the
``mtp_block.*`` parameters map onto the ``mtp.*`` checkpoint keys.

Runs on CPU (set ``CUDA_VISIBLE_DEVICES=""``): the eager attention path is selected with
``XTUNER_HF_IMPL`` because the flash-attention kernels need a GPU. The switch is on for the test class
only: left in the environment it would move every later test of the session onto the HF kernels too.
"""

import os
import unittest

import parametrize
import torch
import torch.nn.functional as F

from xtuner.v1.datasets.collator import sft_llm_collator
from xtuner.v1.datasets.data_item import DataItem
from xtuner.v1.model.dense.dense import DEVICE, DenseModelOutputs, dense_mtp_hf_keys
from xtuner.v1.model.dense.qwen3 import Qwen3DenseConfig
from xtuner.v1.model.dense.qwen3vl_text import Qwen3VLTextDense
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.module.mtp import MTPConfig


class _TinyVLTextDenseConfig(Qwen3DenseConfig):
    """A tiny tower built as ``Qwen3VLTextDense``, the class whose own
    ``forward`` the Qwen3.5 dense text towers inherit."""

    def build(self) -> Qwen3VLTextDense:
        return Qwen3VLTextDense(self)


_TOWERS = {"dense": Qwen3DenseConfig, "vl": _TinyVLTextDenseConfig}


def _config(mtp_config: MTPConfig | None, tower: str = "dense", **kwargs) -> Qwen3DenseConfig:
    return _TOWERS[tower](
        vocab_size=256,
        max_position_embeddings=512,
        bos_token_id=2,
        eos_token_id=3,
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16),
        mtp_config=mtp_config,
        return_hidden_states=True,
        **kwargs,
        compile_cfg=False,
    )


def _model(mtp_config: MTPConfig | None, tower: str = "dense"):
    torch.manual_seed(0)
    with torch.device(DEVICE):
        model = _config(mtp_config, tower=tower).build()
    model.init_weights()
    return model


def _batch(lengths=(20, 12)):
    """Two packed sequences of supervised tokens, as produced by the SFT
    collator."""
    generator = torch.Generator().manual_seed(1)
    items = []
    for length in lengths:
        tokens = torch.randint(4, 256, (length,), generator=generator).tolist()
        items.append(DataItem(input_ids=tokens, labels=list(tokens), num_tokens=length))
    (packed,) = sft_llm_collator([items], pack_max_length=sum(lengths), padding_token_idx=0, pack_to_max_length=False)
    packed["shifted_labels"] = packed["shifted_labels"].to(DEVICE)
    packed["seq_ctx"].to(DEVICE)
    return packed


class TestDenseMTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read when a model is built, so it has to be on before the tests and off again afterwards:
        # left on, the dense compile test of the same session cannot trace the HF kernels.
        cls._previous_hf_impl = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "true"

    @classmethod
    def tearDownClass(cls):
        if cls._previous_hf_impl is None:
            os.environ.pop("XTUNER_HF_IMPL", None)
        else:
            os.environ["XTUNER_HF_IMPL"] = cls._previous_hf_impl

    @parametrize.parametrize("tower", ["dense", "vl"])
    def test_mtp_loss_matches_reference(self, tower):
        """Depth-1 MTP: predict token i+2 from the last decoder layer's hidden state at i and the
        embedding of token i+1, per packed sequence. The reference re-walks the model's own modules.
        ``Dense`` and ``Qwen3VLTextDense`` (the forward the Qwen3.5 dense towers inherit) each carry the
        MTP call."""
        scaling = 0.3
        model = _model(MTPConfig(num_layers=1, loss_scaling_factor=scaling), tower=tower)
        data = _batch()
        seq_ctx = data["seq_ctx"]
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        self.assertEqual(len(loss_ctx["mtp"]), 1)

        outputs = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        self.assertIsInstance(outputs, DenseModelOutputs)
        self.assertIsNotNone(outputs.mtp_loss)

        input_ids = seq_ctx.input_ids
        shifted_labels = data["shifted_labels"]
        hidden = outputs.hidden_states[-1]  # last decoder layer, before the final norm
        cos, sin = model.rotary_emb(hidden, seq_ctx.position_ids)
        mtp_layer = model.mtp_block.layers[0]

        # Main loss reference checks the walk itself (labels at i are the token at i+1).
        lm_logits = F.linear(model.norm(hidden), model.lm_head.weight)
        lm_reference = F.cross_entropy(lm_logits.flatten(0, 1), shifted_labels.flatten(), ignore_index=-100)
        self.assertAlmostEqual(outputs.loss.item(), lm_reference.item(), places=4)

        # MTP reference: token i+1 embeddings and labels rolled one further, inside each packed sequence.
        next_embeds = torch.zeros_like(hidden)
        mtp_labels = torch.full_like(shifted_labels, -100)
        boundaries = seq_ctx.cu_seq_lens_k.tolist()
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            next_embeds[:, start : end - 1] = model.embed_tokens(input_ids[:, start + 1 : end])
            mtp_labels[:, start : end - 1] = shifted_labels[:, start + 1 : end]
        projected = mtp_layer.eh_proj(torch.cat([mtp_layer.enorm(next_embeds), mtp_layer.hnorm(hidden)], dim=-1))
        mtp_hidden = mtp_layer.decoder_layer(projected, position_embeddings=(cos, sin), seq_ctx=seq_ctx)[
            "hidden_states"
        ]
        mtp_logits = F.linear(mtp_layer.final_layernorm(mtp_hidden), model.lm_head.weight)
        mtp_reference = F.cross_entropy(mtp_logits.flatten(0, 1), mtp_labels.flatten(), ignore_index=-100)
        self.assertTrue(mtp_labels.ne(-100).any())
        self.assertAlmostEqual(outputs.mtp_loss.item() / scaling, mtp_reference.item(), places=4)

    def test_mtp_gradients_flow(self):
        model = _model(MTPConfig(num_layers=1))
        data = _batch()
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        outputs = model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx)
        (outputs.loss + outputs.mtp_loss).backward()
        for name, param in model.mtp_block.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name)
        self.assertIsNotNone(model.embed_tokens.weight.grad)

    def test_two_depth_mtp_wiring(self):
        """With two depths the loss is the mean of the per-depth CE losses,
        scaled once.

        The reference
        re-runs the (model-agnostic) MTP block exactly as ``Dense._mtp_forward`` feeds it.
        """
        scaling = 0.5
        model = _model(MTPConfig(num_layers=2, loss_scaling_factor=scaling))
        data = _batch()
        seq_ctx = data["seq_ctx"]
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        self.assertEqual(len(loss_ctx["mtp"]), 2)
        outputs = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)

        hidden = outputs.hidden_states[-1]
        cos, sin = model.rotary_emb(hidden, seq_ctx.position_ids)
        mtp_outputs = model.mtp_block(
            hidden,
            embed_tokens_fn=model.embed_tokens,
            position_embeddings=(cos, sin),
            seq_ctx=seq_ctx.copy(
                input_ids=seq_ctx.input_ids.clone(),
                position_ids=seq_ctx.position_ids.clone(),
                inputs_embeds=None,
            ),
        )
        depth_losses = [model.lm_head(h["hidden_states"], ctx)[0] for h, ctx in zip(mtp_outputs, loss_ctx["mtp"])]
        self.assertNotAlmostEqual(depth_losses[0].item(), depth_losses[1].item(), places=3)
        self.assertAlmostEqual(outputs.mtp_loss.item(), (sum(depth_losses) / 2 * scaling).item(), places=5)

    def test_frozen_mtp_keeps_weights_without_training(self):
        model = _model(MTPConfig(num_layers=1, frozen=True))
        self.assertTrue(all(not param.requires_grad for param in model.mtp_block.parameters()))
        data = _batch()
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        self.assertNotIn("mtp", loss_ctx)
        outputs = model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx)
        self.assertIsNone(outputs.mtp_loss)
        outputs.loss.backward()
        self.assertTrue(all(param.grad is None for param in model.mtp_block.parameters()))

    def test_without_mtp(self):
        model = _model(None)
        self.assertIsNone(model.mtp_block)
        data = _batch()
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        self.assertNotIn("mtp", loss_ctx)
        self.assertIsNone(model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx).mtp_loss)

    def test_mtp_rejected_on_value_head(self):
        from xtuner.v1.model.base import HeadConfig

        with self.assertRaises(ValueError):
            _config(MTPConfig(num_layers=1), head_config=HeadConfig(type="value_head"))

    def test_mtp_hf_keys(self):
        cases = {
            "mtp_block.layers.0.enorm.weight": ["mtp.pre_fc_norm_embedding.weight"],
            "mtp_block.layers.0.hnorm.weight": ["mtp.pre_fc_norm_hidden.weight"],
            "mtp_block.layers.0.eh_proj.weight": ["mtp.fc.weight"],
            "mtp_block.layers.0.final_layernorm.weight": ["mtp.norm.weight"],
            "mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight": ["mtp.layers.0.self_attn.q_proj.weight"],
            "mtp_block.layers.1.decoder_layer.mlp.down_proj.weight": ["mtp.layers.1.mlp.down_proj.weight"],
            "layers.0.mlp.down_proj.weight": None,
            "mtp_block_unrelated.weight": None,
        }
        for key, expected in cases.items():
            self.assertEqual(dense_mtp_hf_keys(key), expected, key)

        model = _model(MTPConfig(num_layers=1))
        mapped = {
            model.to_hf_key_list(name)[0] for name, _ in model.named_parameters() if name.startswith("mtp_block.")
        }
        self.assertIn("mtp.fc.weight", mapped)
        self.assertIn("mtp.pre_fc_norm_embedding.weight", mapped)
        self.assertIn("mtp.layers.0.self_attn.q_proj.weight", mapped)
        self.assertTrue(all(key.startswith("mtp.") for key in mapped))
