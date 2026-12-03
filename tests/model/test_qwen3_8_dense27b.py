"""Qwen3.8-27B size config (``model_type: qwen3_5``, dense 27B text tower).

``QWEN3_8_27B_PATH`` must point to the official checkpoint directory. The config and key-coverage tests
only read ``config.json`` and the safetensors headers, so they run on CPU without materializing any
weight; the decoder-layer parity test loads only the tested layer, and the save/load round trip
shards the whole model with FSDP (one GPU per rank for both).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import parametrize
import torch
import torch.distributed as dist
from safetensors import safe_open

from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model import Qwen3_5_VLDense27BConfig
from xtuner.v1.model.base import BaseModel
from xtuner.v1.model.compose.qwen3_vl.modeling_vision import init_world_mesh
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDense27BConfig
from xtuner.v1.module.mtp import MTPConfig


QWEN3_8_27B_PATH = os.environ.get("QWEN3_8_27B_PATH")


class _NoStream:
    """Stand-in for ``torch.cuda.Stream`` so the vision tower can be built on a
    CPU-only host."""

    def wait_stream(self, *args, **kwargs):
        pass

    def synchronize(self, *args, **kwargs):
        pass


def _tensor_of(module, name):
    for named in (module.named_parameters(), module.named_buffers()):
        for param_name, tensor in named:
            if param_name == name:
                return tensor
    return None


@unittest.skipUnless(QWEN3_8_27B_PATH, "QWEN3_8_27B_PATH is not set")
class TestQwen3_8_VLDense27B(DeterministicDDPTestCase):
    def test_text_config_matches_hf(self):
        hf_cfg = Qwen3_5Config.from_pretrained(QWEN3_8_27B_PATH)
        hf_text = hf_cfg.text_config
        cfg = Qwen3_5_VLTextDense27BConfig()
        self.assertEqual(cfg.vocab_size, hf_text.vocab_size)
        self.assertEqual(cfg.max_position_embeddings, hf_text.max_position_embeddings)
        self.assertEqual(cfg.pad_token_id, hf_text.pad_token_id)
        self.assertEqual(cfg.eos_token_id, hf_text.eos_token_id)
        self.assertEqual(cfg.num_hidden_layers, hf_text.num_hidden_layers)
        self.assertEqual(cfg.hidden_size, hf_text.hidden_size)
        self.assertEqual(cfg.intermediate_size, hf_text.intermediate_size)
        self.assertEqual(cfg.rms_norm_eps, hf_text.rms_norm_eps)
        self.assertEqual(cfg.hidden_act, hf_text.hidden_act)
        self.assertEqual(cfg.tie_word_embeddings, hf_text.tie_word_embeddings)
        self.assertEqual(cfg.layers_type, list(hf_text.layer_types))
        self.assertEqual(cfg.attention.num_attention_heads, hf_text.num_attention_heads)
        self.assertEqual(cfg.attention.num_key_value_heads, hf_text.num_key_value_heads)
        self.assertEqual(cfg.attention.head_dim, hf_text.head_dim)
        self.assertEqual(cfg.attention.with_gate, hf_text.attn_output_gate)
        self.assertEqual(cfg.attention.qkv_bias, hf_text.attention_bias)
        self.assertEqual(cfg.attention.dropout, hf_text.attention_dropout)
        self.assertEqual(cfg.linear_attention.num_value_heads, hf_text.linear_num_value_heads)
        self.assertEqual(cfg.linear_attention.num_key_heads, hf_text.linear_num_key_heads)
        self.assertEqual(cfg.linear_attention.key_head_dim, hf_text.linear_key_head_dim)
        self.assertEqual(cfg.linear_attention.value_head_dim, hf_text.linear_value_head_dim)
        self.assertEqual(cfg.linear_attention.conv_kernel_dim, hf_text.linear_conv_kernel_dim)
        rope = hf_text.rope_parameters
        self.assertEqual(cfg.rope_parameters_cfg.rope_theta, rope["rope_theta"])
        self.assertEqual(list(cfg.rope_parameters_cfg.mrope_section), list(rope["mrope_section"]))
        self.assertEqual(cfg.rope_parameters_cfg.partial_rotary_factor, rope["partial_rotary_factor"])

    def test_compose_config_matches_hf(self):
        hf_cfg = Qwen3_5Config.from_pretrained(QWEN3_8_27B_PATH)
        hf_vision = hf_cfg.vision_config
        cfg = Qwen3_5_VLDense27BConfig()
        self.assertEqual(cfg.vision_config.depth, hf_vision.depth)
        self.assertEqual(cfg.vision_config.hidden_size, hf_vision.hidden_size)
        self.assertEqual(cfg.vision_config.num_attention_heads, hf_vision.num_heads)
        self.assertEqual(cfg.vision_config.intermediate_size, hf_vision.intermediate_size)
        self.assertEqual(cfg.vision_config.deepstack_visual_indexes, list(hf_vision.deepstack_visual_indexes))
        self.assertEqual(cfg.vision_config.patch_size, hf_vision.patch_size)
        self.assertEqual(cfg.vision_config.spatial_merge_size, hf_vision.spatial_merge_size)
        self.assertEqual(cfg.vision_config.temporal_patch_size, hf_vision.temporal_patch_size)
        self.assertEqual(cfg.vision_config.num_position_embeddings, hf_vision.num_position_embeddings)
        self.assertEqual(cfg.projector_config.vision_hidden_size, hf_vision.hidden_size)
        self.assertEqual(cfg.projector_config.text_hidden_size, hf_vision.out_hidden_size)
        self.assertEqual(cfg.image_token_id, hf_cfg.image_token_id)
        self.assertEqual(cfg.video_token_id, hf_cfg.video_token_id)
        self.assertEqual(cfg.vision_start_token_id, hf_cfg.vision_start_token_id)
        self.assertEqual(cfg.vision_end_token_id, hf_cfg.vision_end_token_id)

    @parametrize.parametrize("with_mtp", [False, True])
    def test_meta_key_and_shape_coverage(self, with_mtp):
        """Every XTuner parameter must map onto a checkpoint tensor of the same
        shape.

        Without MTP the
        ``mtp.*`` tensors are the only ones XTuner has no parameter for; with ``mtp_config`` set, the
        Dense MTP block covers all of them.
        """
        index_path = Path(QWEN3_8_27B_PATH) / "model.safetensors.index.json"
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        handles = {}

        def hf_shape(key):
            shard = str(Path(QWEN3_8_27B_PATH) / weight_map[key])
            if shard not in handles:
                handles[shard] = safe_open(shard, framework="pt")
            return tuple(handles[shard].get_slice(key).get_shape())

        # Meta device keeps the build free of weight materialization at any model size.
        config = Qwen3_5_VLDense27BConfig()
        if with_mtp:
            config.text_config.mtp_config = MTPConfig(num_layers=1)
        if torch.cuda.is_available():
            with torch.device("meta"):
                model = config.build()
        else:
            with torch.device("meta"), mock.patch.object(torch.cuda, "Stream", _NoStream):
                model = config.build()

        expected = set()
        for tower in (m for m in model.modules() if isinstance(m, BaseModel)):
            tower._init_load_spec()
            for name, spec in tower.load_spec_mapping.items():
                keys = list(spec.global_hf_keys)
                expected.update(keys)
                tensor = _tensor_of(tower, name)
                if tensor is None or tensor.ndim == 0:
                    continue
                shapes = [hf_shape(key) for key in keys]
                if len(shapes) == 1:
                    self.assertEqual(shapes[0], tuple(tensor.shape), f"{type(tower).__name__}.{name}")
                else:  # fused parameter (qkv / gated MLP): the HF parts concatenate along dim 0
                    self.assertEqual(sum(s[0] for s in shapes), tensor.shape[0], f"{type(tower).__name__}.{name}")
                    for shape in shapes:
                        self.assertEqual(shape[1:], tuple(tensor.shape[1:]), f"{type(tower).__name__}.{name}")

        self.assertEqual(expected - set(weight_map), set(), "XTuner expects keys missing from the checkpoint")
        uncovered = set(weight_map) - expected
        if with_mtp:
            self.assertEqual(uncovered, set(), f"checkpoint keys without an XTuner parameter: {sorted(uncovered)[:8]}")
        else:
            self.assertEqual(
                {key.split(".")[0] for key in uncovered},
                {"mtp"},
                f"checkpoint keys without an XTuner parameter: {sorted(uncovered)[:8]}",
            )
            self.assertEqual(len(uncovered), 15)

    @parametrize.parametrize("device,layer_idx", [("cuda", 3), ("cuda", 0)])
    def test_decoder_layer_bitwise_parity(self, device, layer_idx):
        # One decoder layer (full=3 / linear=0) -> final norm -> lm_head -> CE loss -> backward.
        # Under XTUNER_HF_IMPL (eager) the layer output, the loss, and the input gradient dL/dx must all
        # match HF bitwise -- i.e. forward AND backward parity at the layer level. Only this layer + norm
        # + lm_head are materialized/loaded on GPU, so this runs without fitting the 27B model.
        import torch.nn.functional as F

        from xtuner.v1.utils import HFCheckpointLoader

        self.create_pg(device)
        with self.hf_impl():
            loader = HFCheckpointLoader(QWEN3_8_27B_PATH)

            # ---- XTuner: build the full tower on meta, materialize only layer/norm/lm_head ----
            with torch.device("meta"):
                cfg = Qwen3_5_VLTextDense27BConfig(compile_cfg=False)
                model = cfg.build()
            layer_type = cfg.layers_type[layer_idx]
            is_linear = layer_type == "linear_attention"
            xt_layer = model.layers[str(layer_idx)]
            self.materialize_submodule(model, xt_layer, loader)
            self.materialize_submodule(model, model.norm, loader)
            self.materialize_submodule(model, model.lm_head, loader)
            model.rotary_emb.to("cuda")  # built on CPU with real buffers even under meta; no checkpoint weights

            # ---- HF: meta-build the full compose, then materialize only the layer/norm/lm_head we touch.
            hf_cfg = Qwen3_5Config.from_pretrained(QWEN3_8_27B_PATH)
            hf_cfg._attn_implementation = "eager"
            hf_cfg.text_config._attn_implementation = "eager"
            hf_cfg.vision_config._attn_implementation = "eager"
            with torch.device("meta"):
                hf_compose = Qwen3_5ForConditionalGeneration(hf_cfg).eval()
            hf_layer = hf_compose.model.language_model.layers[layer_idx]
            hf_norm = hf_compose.model.language_model.norm
            hf_lm_head = hf_compose.lm_head
            self.materialize_submodule(hf_compose, hf_layer, loader)
            self.materialize_submodule(hf_compose, hf_norm, loader)
            self.materialize_submodule(hf_compose, hf_lm_head, loader)

            seq = 16
            ids = torch.randint(0, 1000, (1, seq), device="cuda")
            seq_ctx = SequenceContext.from_input_ids(input_ids=(ids,))
            seq_ctx.to("cuda")
            cos, sin = model.rotary_emb(
                torch.empty(1, seq, cfg.hidden_size, device="cuda", dtype=torch.bfloat16), seq_ctx.position_ids
            )
            labels = torch.randint(0, cfg.vocab_size, (seq,), device="cuda")
            base = torch.randn(1, seq, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)

            # full attention needs a causal mask; the linear (GatedDeltaNet) layer ignores it.
            attn_mask = (
                None
                if is_linear
                else torch.triu(
                    torch.full((seq, seq), float("-inf"), device="cuda", dtype=torch.bfloat16), diagonal=1
                )[None, None]
            )

            x_hf = base.clone().requires_grad_(True)
            o_hf = hf_layer(x_hf, position_embeddings=(cos, sin), attention_mask=attn_mask)
            o_hf = o_hf[0] if isinstance(o_hf, tuple) else o_hf
            loss_hf = F.cross_entropy(hf_lm_head(hf_norm(o_hf)).reshape(-1, cfg.vocab_size), labels)
            loss_hf.backward()

            x_xt = base.clone().requires_grad_(True)
            o_xt = xt_layer(x_xt, position_embeddings=(cos, sin), seq_ctx=seq_ctx)["hidden_states"]
            loss_xt = F.cross_entropy(
                F.linear(model.norm(o_xt), model.lm_head.weight).reshape(-1, cfg.vocab_size), labels
            )
            loss_xt.backward()

        # forward (layer output), loss, and backward (dL/dx) must all be bitwise.
        out_diff = (o_hf.float() - o_xt.float().reshape(o_hf.shape)).abs().max().item()
        loss_diff = (loss_hf.float() - loss_xt.float()).abs().item()
        grad_diff = (x_hf.grad.float() - x_xt.grad.float()).abs().max().item()  # type: ignore[union-attr]
        self.assertEqual(out_diff, 0.0, f"layer {layer_idx} [{layer_type}] output not bitwise: max diff {out_diff}")
        self.assertEqual(loss_diff, 0.0, f"layer {layer_idx} [{layer_type}] loss not bitwise: {loss_diff}")
        self.assertEqual(grad_diff, 0.0, f"layer {layer_idx} [{layer_type}] dL/dx not bitwise: max diff {grad_diff}")
        dist.barrier()

    @parametrize.parametrize("device", [("cuda",)])
    def test_save_hf_round_trip(self, device):
        # ``mtp_config`` is set, so the Dense MTP block covers the 15 ``mtp.*`` tensors as well: every
        # checkpoint tensor must survive load -> FSDP shard -> save bit for bit.
        self.create_pg(device)

        with torch.device("meta"):
            model_cfg = Qwen3_5_VLDense27BConfig(compile_cfg=False)
            model_cfg.text_config.mtp_config = MTPConfig(num_layers=1)
            model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(cpu_offload=False, requires_grad=False)
        model.vision_tower.fsdp_mesh = init_world_mesh()
        model.vision_tower.fsdp_config = fsdp_config
        model.fully_shard(fsdp_config=fsdp_config)

        with tempfile.TemporaryDirectory() as tmpdir:
            syncdir = [tmpdir]
            dist.broadcast_object_list(syncdir, src=0)
            tmpdir = Path(syncdir[0])
            # Strict load: raises if any parameter is missing. That every checkpoint key (``mtp.*``
            # included) has a parameter is asserted by ``test_meta_key_and_shape_coverage``.
            model.from_hf(QWEN3_8_27B_PATH)
            model.save_hf(tmpdir)

            origin_hf_path = Path(QWEN3_8_27B_PATH)
            saved_index_path = tmpdir / "model.safetensors.index.json"
            if dist.get_rank() == 0:
                with open(origin_hf_path / "model.safetensors.index.json") as f:
                    origin_index = json.load(f)
                with open(saved_index_path) as f:
                    saved_index = json.load(f)
                self.assertEqual(set(saved_index["weight_map"]), set(origin_index["weight_map"]))

                handles: dict = {}
                for key, origin_file in origin_index["weight_map"].items():
                    paths = [str(origin_hf_path / origin_file), str(tmpdir / saved_index["weight_map"][key])]
                    for path in paths:
                        if path not in handles:
                            handles[path] = safe_open(path, framework="pt")
                    origin_tensor = handles[paths[0]].get_tensor(key)
                    saved_tensor = handles[paths[1]].get_tensor(key)
                    self.assertTrue(torch.equal(origin_tensor, saved_tensor), f"Tensor mismatch for key: {key}")

                safetensor_keys: list[str] = []
                for safetensors_path in tmpdir.glob("*.safetensors"):
                    with safe_open(str(safetensors_path), framework="pt") as fh:
                        safetensor_keys.extend(fh.keys())
                self.assertListEqual(sorted(safetensor_keys), sorted(saved_index["weight_map"]))

        dist.barrier()

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))
