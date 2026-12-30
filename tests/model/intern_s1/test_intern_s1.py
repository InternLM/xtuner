"""Intern-S1 / InternVL 视觉模型公开行为测试。

TestInternS1
    test_interns1_text_run / test_interns1_image_run / test_fsdp_text_accuracy / test_fsdp_image_accuracy / test_save_hf
    Intern-S1-mini 挂载盘端到端与保存门禁（transformers 5.x 跳过）
TestInternVisionForward
    test_vision_forward_preserves_batch_dim  无 monkeypatch 下 InternS1/InternVL 视觉前向 batch=1/2 保持输出形状
TestInternS1VisionContracts
    test_iter_fsdp_blocks_returns_encoder_layers  InternS1VisionModel 声明 encoder.layer 为 FSDP 单元
    test_attention_caches_production_op_and_dispatches_live_oracle  生产算子构造期缓存且前向实时响应 XTUNER_HF_IMPL
TestInternComposeFailFastAndFullyShard
    test_inherits_base_compose_fully_shard_and_prefetch_chain  InternS1 复用 BaseComposeModel.fully_shard 并生成 4 条跨塔预取边
    test_placeholder_mismatch_raises_value_error_instead_of_swallowing  视觉占位符与特征计数不匹配直接抛 ValueError 不再乘零吞错
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import parametrize
import pytest
import torch
import torch.distributed as dist
from packaging.version import Version
from PIL import Image
from safetensors import safe_open

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers import __version__ as transformers_version
from xtuner._testing import DeterministicDDPTestCase, patch_hf_rms_norm
from xtuner.v1.config import FSDPConfig
from xtuner.v1.datasets.mllm_tokenize_fn.intern_s1_vl_process import build_transform, dynamic_preprocess
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model import InternS1MiniConfig
from xtuner.v1.model.core.backbone import SequenceContext
from xtuner.v1.model.intern_s1 import InternS1VisionConfig
from xtuner.v1.model.internvl import InternVLVisionConfig
from xtuner.v1.utils.test_utils import init_data_mesh, preprocess_intern_s1


# Intern-S1-mini
INTERNS1_DENSE_PATH = os.environ.get("INTERNS1_DENSE_PATH", "")


@unittest.skipIf(
    Version(transformers_version) >= Version("5.0.0"),
    "intern-s1 model is break for transformers 5.x, "
    f"skip until model is updated. Current transformers version: {transformers_version}",
)
class TestInternS1(DeterministicDDPTestCase):
    @parametrize.parametrize(
        "device,tol",
        [
            ("cuda", 1e-2),
        ],
    )
    def test_interns1_text_run(self, device, tol):
        self.create_pg(device)

        hf_config = AutoConfig.from_pretrained(
            INTERNS1_DENSE_PATH,
            trust_remote_code=True,
        )
        hf_config.text_config.attn_implementation = "flash_attention_2"
        hf_config.vision_config.attn_implementation = "flash_attention_2"
        hf_model = AutoModelForCausalLM.from_pretrained(
            INTERNS1_DENSE_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda"
        ).eval()  # avoid open drop_path
        patch_hf_rms_norm(hf_model)

        tokenizer = AutoTokenizer.from_pretrained(INTERNS1_DENSE_PATH, trust_remote_code=True)
        input_ids = tokenizer("吃葡萄不吐葡萄皮", return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            output = hf_model(
                input_ids=input_ids,
                labels=input_ids.clone(),
            )
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            model_cfg = InternS1MiniConfig()
            model_cfg.compile_cfg = False
            interns1_model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        interns1_model.from_hf(INTERNS1_DENSE_PATH)
        interns1_model.eval()  # avoid open drop_path

        loss_cfg = CELossConfig()

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]

        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to(device),))

        seq_ctx_list = [seq_ctx]
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]

        with torch.no_grad():
            output = interns1_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=tol, rtol=tol))

    @parametrize.parametrize(
        "device,sp_size,tol",
        [
            ("cuda", 1, 1e-2),
            ("cuda", 2, 1e-2),
        ],
    )
    def test_interns1_image_run(self, device, sp_size, tol):
        self.create_pg(device)

        hf_config = AutoConfig.from_pretrained(
            INTERNS1_DENSE_PATH,
            trust_remote_code=True,
        )
        hf_config.text_config.attn_implementation = "flash_attention_2"
        hf_config.vision_config.attn_implementation = "flash_attention_2"
        hf_model = AutoModelForCausalLM.from_pretrained(
            INTERNS1_DENSE_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map=device
        ).eval()  # avoid open drop_path
        patch_hf_rms_norm(hf_model)

        tokenizer = AutoTokenizer.from_pretrained(INTERNS1_DENSE_PATH, trust_remote_code=True)

        conversations = [{"from": "human", "value": "<image>\nPlease describe the image shortly."}]
        image_path = "tests/resource/mscoco_twocat_000000039769.jpg"
        image = Image.open(image_path).convert("RGB")
        images = dynamic_preprocess(
            image,
            min_num=1,
            max_num=12,
            image_size=448,
            use_thumbnail=True,
        )
        transform = build_transform(is_train=False, input_size=448, pad2square=False, normalize_type="imagenet")
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        # Ensure that there is only one patch if dynamic image size is not enabled
        num_patches = pixel_values.size(0)

        ret = preprocess_intern_s1([conversations], tokenizer, [256 * num_patches])
        input_ids = torch.tensor(ret["input_ids"])[None].cuda()
        pixel_values = pixel_values.to(device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            output = hf_model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                labels=input_ids.clone(),
            )
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            model_cfg = InternS1MiniConfig()
            model_cfg.compile_cfg = False
            interns1_model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        interns1_model.from_hf(INTERNS1_DENSE_PATH)
        interns1_model.eval()  # avoid open drop_path

        loss_cfg = CELossConfig()

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]

        data_mesh = None
        sp_mesh = None
        if sp_size > 1:
            data_mesh = init_data_mesh(device, sp_size=sp_size)
            sp_mesh = data_mesh["sp"]

        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to("cuda"),))
        seq_ctx.pixel_values = pixel_values
        seq_ctx.to("cuda")
        if sp_size > 1:
            seq_ctx = seq_ctx.split(sp_mesh)

        seq_ctx_list = [seq_ctx]
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=sp_mesh)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]

        with torch.no_grad():
            output = interns1_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=tol, rtol=tol))

    @parametrize.parametrize(
        "device,tol",
        [
            ("cuda", 1e-2),
        ],
    )
    def test_fsdp_text_accuracy(self, device, tol):
        self.create_pg(device)
        hf_config = AutoConfig.from_pretrained(
            INTERNS1_DENSE_PATH,
            trust_remote_code=True,
        )
        hf_config.text_config.attn_implementation = "flash_attention_2"
        hf_config.vision_config.attn_implementation = "flash_attention_2"
        hf_model = AutoModelForCausalLM.from_pretrained(
            INTERNS1_DENSE_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda"
        ).eval()  # avoid open drop_path
        patch_hf_rms_norm(hf_model)

        tokenizer = AutoTokenizer.from_pretrained(INTERNS1_DENSE_PATH, trust_remote_code=True)
        input_ids = tokenizer("吃葡萄不吐葡萄皮", return_tensors="pt").input_ids.to("cuda")

        with torch.no_grad():
            output = hf_model(
                input_ids=input_ids,
                labels=input_ids.clone(),
            )
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            model_cfg = InternS1MiniConfig()
            model_cfg.compile_cfg = False
            interns1_model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(
            cpu_offload=False,
        )

        interns1_model.fully_shard(fsdp_config=fsdp_config)

        interns1_model.from_hf(INTERNS1_DENSE_PATH)
        interns1_model.eval()  # avoid open drop_path

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]
        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to("cuda"),))
        seq_ctx_list = [seq_ctx]
        loss_cfg = CELossConfig()
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]

        with torch.no_grad():
            output = interns1_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=tol, rtol=tol))

    @parametrize.parametrize(
        "device,sp_size, compile, tol",
        [
            ("cuda", 1, False, 1e-2),
            ("cuda", 2, False, 1e-2),
            ("cuda", 1, True, 1e-2),
            ("cuda", 2, True, 1e-2),
        ],
    )
    def test_fsdp_image_accuracy(self, device, sp_size, compile, tol):
        self.create_pg(device)
        hf_config = AutoConfig.from_pretrained(
            INTERNS1_DENSE_PATH,
            trust_remote_code=True,
        )
        hf_config.text_config.attn_implementation = "flash_attention_2"
        hf_config.vision_config.attn_implementation = "flash_attention_2"
        hf_model = AutoModelForCausalLM.from_pretrained(
            INTERNS1_DENSE_PATH, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda"
        ).eval()  # avoid open drop_path
        patch_hf_rms_norm(hf_model)

        tokenizer = AutoTokenizer.from_pretrained(INTERNS1_DENSE_PATH, trust_remote_code=True)
        conversations = [{"from": "human", "value": "<image>\nPlease describe the image shortly."}]
        image_path = "tests/resource/mscoco_twocat_000000039769.jpg"
        image = Image.open(image_path).convert("RGB")
        images = dynamic_preprocess(
            image,
            min_num=1,
            max_num=12,
            image_size=448,
            use_thumbnail=True,
        )
        transform = build_transform(is_train=False, input_size=448, pad2square=False, normalize_type="imagenet")
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)

        # Ensure that there is only one patch if dynamic image size is not enabled
        num_patches = pixel_values.size(0)

        ret = preprocess_intern_s1([conversations], tokenizer, [256 * num_patches])
        input_ids = torch.tensor(ret["input_ids"])[None].cuda()
        image_flags = torch.tensor([1] * num_patches, dtype=torch.long).cuda()
        pixel_values = pixel_values.to(device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            output = hf_model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                labels=input_ids.clone(),
            )
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            model_cfg = InternS1MiniConfig()
            if not compile:
                model_cfg.compile_cfg = False
            interns1_model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(
            cpu_offload=False,
        )
        data_mesh = None
        sp_mesh = None
        if sp_size > 1:
            data_mesh = init_data_mesh(device, sp_size=sp_size)
            sp_mesh = data_mesh["sp"]

        interns1_model.fully_shard(fsdp_config=fsdp_config)

        interns1_model.from_hf(INTERNS1_DENSE_PATH)
        interns1_model.eval()  # avoid open drop_path

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]
        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to("cuda"),))
        seq_ctx.image_flags = image_flags
        seq_ctx.pixel_values = pixel_values
        seq_ctx.to("cuda")
        if sp_size > 1:
            seq_ctx = seq_ctx.split(sp_mesh)

        seq_ctx_list = [seq_ctx]
        loss_cfg = CELossConfig()
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=sp_mesh)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]

        with torch.no_grad():
            output = interns1_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=tol, rtol=tol))

    @parametrize.parametrize(
        "device,tp_size",
        [
            ("cuda", 1),
        ],
    )
    def test_save_hf(self, device, tp_size):
        self.create_pg(device)
        with torch.device("meta"):
            model_cfg = InternS1MiniConfig()
            interns1_model = model_cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(
            tp_size=tp_size,
            cpu_offload=False,
        )

        cache_save_fh = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            syncdir = [tmpdir]
            dist.broadcast_object_list(syncdir, src=0)
            tmpdir = Path(syncdir[0])
            interns1_model.fully_shard(fsdp_config=fsdp_config)
            interns1_model.from_hf(INTERNS1_DENSE_PATH)
            interns1_model.save_hf(tmpdir)

            origin_hf_path = Path(INTERNS1_DENSE_PATH)
            origin_index_path = origin_hf_path / "model.safetensors.index.json"
            saved_index_path = tmpdir / "model.safetensors.index.json"

            # Test saved hf tensor value match the origin hf tensor value
            if dist.get_rank() == 0:
                with open(origin_index_path, "r") as f:
                    origin_index = json.load(f)
                with open(saved_index_path, "r") as f:
                    saved_index = json.load(f)

                for key in origin_index["weight_map"].keys():
                    origin_safetensor_name = origin_index["weight_map"][key]
                    saved_safetensor_name = saved_index["weight_map"][key]

                    origin_sf_fh_name = str(origin_hf_path / origin_safetensor_name)
                    expected_sf_fh_name = str(tmpdir / saved_safetensor_name)

                    if origin_safetensor_name not in cache_save_fh:
                        cache_save_fh[origin_safetensor_name] = safe_open(origin_sf_fh_name, framework="pt")
                    if saved_safetensor_name not in cache_save_fh:
                        cache_save_fh[saved_safetensor_name] = safe_open(expected_sf_fh_name, framework="pt")

                    origin_fh = cache_save_fh[origin_safetensor_name]
                    saved_fh = cache_save_fh[saved_safetensor_name]

                    origin_tensor = origin_fh.get_tensor(key)
                    saved_tensor = saved_fh.get_tensor(key)
                    self.assertTrue(torch.equal(origin_tensor, saved_tensor))

                # Test the tensor number in safetensors match the tensor number in model index
                safetensor_keys = []
                for safetensor_path in tmpdir.glob("*.safetensors"):
                    fh = cache_save_fh[safetensor_path.name]
                    safetensor_keys.extend(fh.keys())
                    safetensor_keys.sort()
                model_index_keys = list(saved_index["weight_map"].keys())
                model_index_keys.sort()

                self.assertListEqual(safetensor_keys, model_index_keys)
        dist.barrier()

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8"))


class TestInternVisionForward:
    """生产 InternS1/InternVL 视觉模型在 transformers 5.x 单张量 embeddings 下的前向行为。"""

    @pytest.mark.parametrize("config_cls", [InternS1VisionConfig, InternVLVisionConfig])
    @pytest.mark.parametrize("batch", [1, 2])
    def test_vision_forward_preserves_batch_dim(self, config_cls, batch: int) -> None:
        # 无测试 monkeypatch 下 batch=1/2 前向均保持 batch 维并输出 (batch, 5, 32)
        config = config_cls(
            image_size=(4, 4),
            patch_size=(2, 2),
            num_hidden_layers=1,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            attn_impl="eager_attention",
            attention_bias=False,
            use_qk_norm=False,
        )
        model = config.build().eval()
        pixel_values = torch.randn(batch, 3, 4, 4)

        with torch.no_grad():
            output = model(pixel_values)

        assert output.last_hidden_state.shape == (batch, 5, 32)


class TestInternS1VisionContracts:
    """InternS1 视觉塔 FSDP 单元声明与实时 oracle 分派行为。"""

    def _tiny_vision_config(self, attn_impl: str = "eager_attention") -> InternS1VisionConfig:
        return InternS1VisionConfig(
            image_size=(4, 4),
            patch_size=(2, 2),
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            attn_impl=attn_impl,  # type: ignore[arg-type]
            attention_bias=False,
            use_qk_norm=False,
        )

    def test_iter_fsdp_blocks_returns_encoder_layers(self) -> None:
        # 验证 InternS1VisionModel 覆写 fsdp_block_groups 返回已注册 encoder.layer，供 FSDP 分片与跨塔预取使用
        model = self._tiny_vision_config().build()
        groups = model.fsdp_block_groups(FSDPConfig())
        assert len(groups) == 1
        assert groups[0].blocks is model.encoder.layer
        assert len(groups[0].blocks) == 2

    def test_attention_caches_production_op_and_dispatches_live_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证构造期缓存生产注意力算子，前向按 XTUNER_HF_IMPL 实时切 oracle_op
        from xtuner.v1.model.intern_s1.vision import InternS1VisionAttention

        class _FakeAttnOp:
            def __init__(self, name: str, value: float, oracle: object | None = None) -> None:
                self.name = name
                self.value = value
                self._oracle = oracle

            def oracle_op(self) -> "_FakeAttnOp":
                return self._oracle if isinstance(self._oracle, _FakeAttnOp) else self

            def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> dict:
                return {"raw_output": torch.full_like(q, self.value), "softmax_lse": None, "attn_logits": None}

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        flex_attn = InternS1VisionAttention(self._tiny_vision_config(attn_impl="flex_attention"))
        assert flex_attn.attn_op.name == "flex"

        attn = InternS1VisionAttention(self._tiny_vision_config())
        oracle = _FakeAttnOp("oracle", 2.0)
        attn.attn_op = _FakeAttnOp("prod", 1.0, oracle)  # type: ignore[assignment]
        hidden_states = torch.randn(1, 2, 32)
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        out_prod = attn(hidden_states)
        torch.testing.assert_close(out_prod.raw_output, torch.full((1, 4, 2, 8), 1.0))
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = attn(hidden_states)
        torch.testing.assert_close(out_oracle.raw_output, torch.full((1, 4, 2, 8), 2.0))


class TestInternComposeFailFastAndFullyShard:
    """InternS1ForConditionalGeneration 的 BaseComposeModel.fully_shard 复用与占位符 fail-fast 行为。"""

    IMAGE_TOKEN_ID = 99

    def _build_tiny_intern_s1(self):
        from xtuner.v1.model.intern_s1 import (
            InternS1BaseConfig,
            InternS1ProjectorConfig,
            InternS1VisionConfig,
        )
        from xtuner.v1.model.qwen3 import Qwen3DenseConfig
        from xtuner.v1.module.attention import MHAConfig
        from xtuner.v1.module.rms_norm import RMSNormConfig

        cfg = InternS1BaseConfig(
            vision_config=InternS1VisionConfig(
                image_size=(4, 4),
                patch_size=(2, 2),
                num_hidden_layers=2,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                attn_impl="eager_attention",
                attention_bias=False,
                use_qk_norm=False,
            ),
            projector_config=InternS1ProjectorConfig(
                vision_hidden_size=32,
                text_hidden_size=32,
                downsample_ratio=0.5,
            ),
            text_config=Qwen3DenseConfig(
                vocab_size=128,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=2,
                num_hidden_layers=1,
                hidden_size=32,
                intermediate_size=64,
                norm_cfg=RMSNormConfig(eps=1e-6, op_backend="torch"),
                hidden_act="silu",
                attention=MHAConfig(
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    head_dim=8,
                    qk_norm=True,
                    attn_impl="eager_attention",
                ),
                compile_cfg=False,
            ),
            image_token_id=self.IMAGE_TOKEN_ID,
            downsample_ratio=0.5,
            compile_cfg=False,
        )
        torch.manual_seed(0)
        return cfg.build().eval()

    def test_inherits_base_compose_fully_shard_and_prefetch_chain(self) -> None:
        # 验证 InternS1ForConditionalGeneration 直接继承 BaseComposeModel.fully_shard，且自动推导的 4 条预取边完整对齐
        from xtuner.v1.model.core.compose import BaseComposeModel
        from xtuner.v1.model.intern_s1.modeling import InternS1ForConditionalGeneration

        assert InternS1ForConditionalGeneration.fully_shard is BaseComposeModel.fully_shard

        model = self._build_tiny_intern_s1()
        assert [(s.name, s.config_scope) for s in model.named_towers()] == [
            ("language_model", "text_config"),
            ("vision_tower", "vision_config"),
            ("multi_modal_projector", "root"),
        ]
        chain = model.prefetch_chain()
        assert chain == [
            (model.language_model.embed_tokens, [model.vision_tower.encoder.layer[0]]),
            (model.vision_tower.encoder.layer[-1], [model.multi_modal_projector]),
            (model.multi_modal_projector, [model.language_model]),
            (model.language_model, [model.language_model.layers["0"]]),
        ]

    @pytest.mark.parametrize(
        "token_ids",
        [
            [10, 99, 11, 12, 13],  # 1 个占位符 vs 2 个视觉特征
            [10, 99, 99, 99, 11],  # 3 个占位符 vs 2 个视觉特征
            [10, 11, 12, 13, 14],  # 0 个占位符 vs 2 个视觉特征
        ],
    )
    def test_placeholder_mismatch_raises_value_error_instead_of_swallowing(self, token_ids: list[int]) -> None:
        # 合法计数正常产出有限 logits；占位符与视觉特征数量不匹配时立即抛 ValueError 不再打印 warning 乘零吞错
        # 示例:
        #   pixel_values=(2, 3, 4, 4) -> 2 个视觉特征, input_ids 仅含 1 个 image_token_id
        #   改前: except Exception 打印 warning 并用 vit_embeds.sum()*0 覆盖占位符继续前向
        #   改后: 立即抛 ValueError("Visual features and image placeholder tokens do not match...")
        from typing import cast

        model = self._build_tiny_intern_s1()
        pixel_values = cast(torch.FloatTensor, torch.randn(2, 3, 4, 4, dtype=torch.float32))

        ok_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.tensor([[10, 99, 99, 11, 12]], dtype=torch.long)),), device="cpu"
        )
        ok_ctx.pixel_values = pixel_values
        with torch.no_grad():
            ok_out = model(seq_ctx=ok_ctx, loss_ctx=None)
        assert ok_out["logits"].shape == (1, 5, 128)
        assert torch.isfinite(ok_out["logits"]).all()

        bad_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.tensor([token_ids], dtype=torch.long)),), device="cpu"
        )
        bad_ctx.pixel_values = pixel_values
        with torch.no_grad(), pytest.raises(ValueError, match="do not match"):
            model(seq_ctx=bad_ctx, loss_ctx=None)
