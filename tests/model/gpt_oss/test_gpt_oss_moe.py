import json
import os
import tempfile
from functools import wraps
from pathlib import Path

import parametrize
import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from xtuner._testing import DeterministicDDPTestCase, patch_hf_rms_norm
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model.gpt_oss import GptOss21BA3P6Config, GptOssConfig
from xtuner.v1.model.gpt_oss.ops import GPT_OSS_FLASH_SINK_ATTN, GptOssFlashSinkAttnOp
from xtuner.v1.module.router.greedy import GreedyRouterConfig


GPT_OSS_MINI_PATH = os.environ["GPT_OSS_MINI_PATH"]


def prepare(fn):
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        self.temp_dir = tempfile.TemporaryDirectory()
        ret = fn(self, *args, **kwargs)
        self.temp_dir.cleanup()
        return ret

    return wrapper


class TestGptOss(DeterministicDDPTestCase):
    @parametrize.parametrize(
        "device,dispatcher,ep_size,compile,tol,loss_class",
        [
            # TODO(chenchiyu): The tolerance is relatively high, need to investigate the reason.
            ("cuda", "all2all", 8, False, 3e-2, "cross_entropy"),
            ("cuda", None, 1, False, 3e-2, "cross_entropy"),
            # ("cuda", None, 1, False, 1e-2, "chunk_cross_entropy"),
        ],
    )
    @prepare
    def test_gpt_oss_run(self, device, dispatcher, ep_size, compile, tol, loss_class):
        os.environ["TRITON_CACHE_DIR"] = str(Path(self.temp_dir.name) / "triton_cache")
        self.create_pg(device)

        hf_config = AutoConfig.from_pretrained(GPT_OSS_MINI_PATH)

        hf_model = AutoModelForCausalLM.from_pretrained(
            GPT_OSS_MINI_PATH, dtype=torch.bfloat16, config=hf_config, device_map="cuda"
        )
        hf_model.train()
        patch_hf_rms_norm((hf_model))
        tokenizer = AutoTokenizer.from_pretrained(GPT_OSS_MINI_PATH)
        input_ids = tokenizer("吃葡萄不吐葡萄皮", return_tensors="pt").input_ids.to("cuda")
        # assert input_ids.size(1) > 128
        with torch.no_grad():
            output = hf_model(input_ids=input_ids, labels=input_ids.clone())
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            cfg = GptOss21BA3P6Config(compile_cfg=False)
            cfg.dispatcher = dispatcher
            cfg.ep_size = ep_size
            gpt_oss_model = cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]
        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to("cuda"),))
        loss_cfg = CELossConfig()
        seq_ctx_list = [seq_ctx]
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]
        gpt_oss_model.from_hf(GPT_OSS_MINI_PATH)
        with torch.no_grad():
            output = gpt_oss_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=tol, rtol=tol))

    @parametrize.parametrize(
        "device,dispatcher,ep_size,expert_tp_size",
        [
            ("cuda", "all2all", 4, 1),
            ("cuda", None, 1, 1),
            # Packed expert weights and biases must be canonicalized before
            # applying the FSDP + EP + Expert TP ownership map.
            ("cuda", "all2all", 2, 2),
        ],
    )
    def test_fsdp_accuracy(self, device, dispatcher, ep_size, expert_tp_size):
        self.create_pg(device)

        hf_config = AutoConfig.from_pretrained(GPT_OSS_MINI_PATH)
        hf_model = AutoModelForCausalLM.from_pretrained(
            GPT_OSS_MINI_PATH, dtype=torch.bfloat16, config=hf_config, device_map="cuda"
        )
        patch_hf_rms_norm((hf_model))
        hf_model.train()
        tokenizer = AutoTokenizer.from_pretrained(GPT_OSS_MINI_PATH)
        input_ids = tokenizer("吃葡萄不吐葡萄皮", return_tensors="pt").input_ids.to("cuda")
        # assert input_ids.size(1) > 128
        with torch.no_grad():
            output = hf_model(
                input_ids=input_ids,
                labels=input_ids.clone(),
            )
        expected_loss = output.loss

        del hf_model
        torch.cuda.empty_cache()

        with torch.device("meta"):
            cfg = GptOss21BA3P6Config(compile_cfg=False)
            cfg.ep_size = ep_size
            cfg.expert_tp_size = expert_tp_size
            cfg.dispatcher = dispatcher
            gpt_oss_model = cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(
            ep_size=ep_size,
            cpu_offload=False,
        )

        shift_input_ids = input_ids[:, :-1]
        shifted_labels = input_ids[:, 1:]
        seq_ctx = SequenceContext.from_input_ids(input_ids=(shift_input_ids.to("cuda"),))
        loss_cfg = CELossConfig()
        seq_ctx_list = [seq_ctx]
        LossContext = loss_cfg.loss_ctx_cls
        loss_ctx = loss_cfg.build(data={"shifted_labels": shifted_labels}, sp_mesh=None)
        loss_ctx_list = [loss_ctx]
        loss_ctx_list = LossContext.build_batches(loss_ctx_list)
        loss_ctx = loss_ctx_list[0]
        seq_ctx = seq_ctx_list[0]
        gpt_oss_model.fully_shard(fsdp_config=fsdp_config)
        gpt_oss_model.from_hf(GPT_OSS_MINI_PATH)

        with torch.no_grad():
            output = gpt_oss_model(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        loss = output["loss"]
        self.assertTrue(torch.allclose(loss, expected_loss.to(loss.dtype), atol=5e-2, rtol=5e-2))

    @parametrize.parametrize(
        "device,dispatcher,ep_size,expert_tp_size",
        [
            ("cuda", None, 1, 1),
            ("cuda", "all2all", 4, 1),
            ("cuda", "all2all", 2, 2),
        ],
    )
    def test_save_hf(self, device, dispatcher, ep_size, expert_tp_size):
        self.create_pg(device)
        with torch.device("meta"):
            cfg = GptOss21BA3P6Config()
            cfg.dispatcher = dispatcher
            cfg.ep_size = ep_size
            cfg.expert_tp_size = expert_tp_size
            gpt_oss_model = cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        fsdp_config = FSDPConfig(
            ep_size=ep_size,
            cpu_offload=False,
        )

        cache_save_fh = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            syncdir = [tmpdir]
            dist.broadcast_object_list(syncdir, src=0)
            tmpdir = Path(syncdir[0])
            gpt_oss_model.fully_shard(fsdp_config=fsdp_config)
            gpt_oss_model.from_hf(GPT_OSS_MINI_PATH)
            gpt_oss_model.save_hf(tmpdir)

            origin_hf_path = Path(GPT_OSS_MINI_PATH)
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


def _tiny_gpt_oss_config(**overrides) -> GptOssConfig:
    from xtuner.v1.module.attention import MHAConfig

    base = dict(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        n_routed_experts=4,
        num_experts_per_tok=2,
        mlp_bias=False,
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qkv_bias=True,
            o_bias=True,
            with_sink=True,
            sliding_window=8,
            attn_impl="eager_attention",
        ),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
    )
    base.update(overrides)
    return GptOssConfig(**base)


class TestGptOssL2AdapterAndOps:
    """GPT-OSS 包、L2 sink op 与模型私有 GptOssWeightAdapter 的公开行为测试。"""

    def test_l2_sink_op_is_cpu_import_safe_and_has_oracle(self):
        # L2 ops 模块顶层零 triton 裸 import；oracle_op 回退到 Torch eager 且 supports_fullgraph_compile=False
        assert isinstance(GPT_OSS_FLASH_SINK_ATTN, GptOssFlashSinkAttnOp)
        assert GPT_OSS_FLASH_SINK_ATTN.supports_fullgraph_compile is False
        oracle = GPT_OSS_FLASH_SINK_ATTN.oracle_op()
        assert oracle.name == "torch"
        assert GPT_OSS_FLASH_SINK_ATTN.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="requires cuda"):
            GPT_OSS_FLASH_SINK_ATTN.require_available("cpu")

        q = torch.randn(1, 4, 8, 8)
        k = torch.randn(1, 2, 8, 8)
        v = torch.randn(1, 2, 8, 8)
        cu = torch.tensor([0, 8], dtype=torch.int32)
        sinks = torch.randn(4)
        out_oracle = oracle(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, s_aux=sinks)["raw_output"]
        assert out_oracle.shape == (1, 8, 4, 8) and torch.isfinite(out_oracle).all()

    def test_weight_adapter_loadspec_cpu_roundtrip(self, tmp_path):
        # 纯 CPU GptOssWeightAdapter + LoadSpec 往返：真实交错权重/bias 经 param_to_safetensor 与 hf_tensor_to_canonical 逐位一致
        from itertools import chain

        from safetensors import safe_open
        from safetensors.torch import save_file

        from xtuner.v1.model.hf import CheckpointIO
        from xtuner.v1.utils.load_spec import LoadSpec

        torch.manual_seed(7)
        model = _tiny_gpt_oss_config().build()
        model.init_weights()
        # 非专家 down_proj 名称经 param_to_safetensor 原样返回不 reshape
        non_exp = torch.randn(32, 16)
        ckpt_io = model.checkpoint_io
        assert isinstance(ckpt_io, CheckpointIO)
        assert ckpt_io.hf_weight_adapter is not None
        assert ckpt_io.hf_weight_adapter.param_to_safetensor(non_exp, "model.layers.0.mlp.down_proj.weight") is non_exp

        hf_tensors = {}
        specs = []
        for name, param in chain(model.named_parameters(), model.named_buffers()):
            clean = model._clean_param_name(name)
            hf_keys = ckpt_io.to_hf_key_list(clean)
            spec = LoadSpec.from_tensor(name=clean, hf_keys=hf_keys, tensor=param)
            names, tensors = ckpt_io._split_hf_tensors_for_save(param.detach(), spec.plan_hf_save())
            for hf_name, tensor in zip(names, tensors, strict=True):
                hf_tensors[hf_name] = tensor.contiguous()
            specs.append((param, spec))

        shard = tmp_path / "gpt_oss_cpu.safetensors"
        save_file(hf_tensors, str(shard))
        with safe_open(str(shard), framework="pt") as f:
            loaded = {k: f.get_tensor(k) for k in f.keys()}
        for param, spec in specs:
            ref = param.detach().clone()
            load_plan = spec.plan_hf_load()
            load_plan.load_into([loaded[k] for k in load_plan.hf_keys], param.data, ckpt_io.hf_tensor_to_canonical)
            assert torch.equal(param.detach(), ref), spec.name

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="save_hf requires CUDA")
    def test_post_3b_keys_and_bitwise_hf_roundtrip(self, tmp_path):
        # post-3B mlp.experts/mlp.gate/router 键映射正确，save_hf -> from_hf 全部参数逐位一致（含交错 gate_up 与 bias）
        torch.manual_seed(7)
        cfg = _tiny_gpt_oss_config()
        model = cfg.build().cuda().to(torch.bfloat16)
        model.init_weights()
        assert model.checkpoint_io.to_hf_key_list("layers.0.mlp.gate.weight") == ["model.layers.0.mlp.router.weight"]
        assert model.checkpoint_io.to_hf_key_list("layers.0.mlp.gate.bias") == ["model.layers.0.mlp.router.bias"]
        assert model.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            "model.layers.0.mlp.experts.gate_up_proj"
        ]
        assert model.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w2.bias") == [
            "model.layers.0.mlp.experts.down_proj_bias"
        ]
        model.save_hf(tmp_path)

        from safetensors import safe_open

        saved_keys = set()
        for shard in Path(tmp_path).glob("*.safetensors"):
            with safe_open(shard, framework="pt") as f:
                saved_keys.update(f.keys())
        assert "model.layers.0.mlp.experts.gate_up_proj" in saved_keys
        assert "model.layers.0.mlp.experts.gate_up_proj_bias" in saved_keys
        assert "model.layers.0.mlp.experts.down_proj" in saved_keys
        assert "model.layers.0.mlp.experts.down_proj_bias" in saved_keys
        assert "model.layers.0.mlp.router.weight" in saved_keys and "model.layers.0.mlp.router.bias" in saved_keys

        restored = _tiny_gpt_oss_config().build().cuda().to(torch.bfloat16)
        restored.from_hf(tmp_path)
        for (name, expected), (_, actual) in zip(model.named_parameters(), restored.named_parameters(), strict=True):
            assert torch.equal(actual, expected), name


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 CUDA devices")
class TestGptOssSPSinkParity(DeterministicDDPTestCase):
    """GPT-OSS with_sink=True 在 L2 Triton sink 核下 SP=2 与 SP=1 的 logits 与 sinks.grad 一致性。"""

    def test_sp2_matches_sp1_logits_and_sinks_grad(self):
        self.create_pg("cuda")
        from xtuner.v1.data_proto import SequenceContext
        from xtuner.v1.module.attention import MHAConfig
        from xtuner.v1.utils.test_utils import init_data_mesh

        cfg = _tiny_gpt_oss_config(
            hidden_size=256,
            attention=MHAConfig(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                qkv_bias=True,
                o_bias=True,
                with_sink=True,
                sliding_window=16,
                attn_impl="flash_attention",
            ),
        )
        torch.manual_seed(11)
        sp_model = cfg.build().to(device="cuda", dtype=torch.bfloat16)
        sp_model.init_weights()
        ref_model = cfg.build().to(device="cuda", dtype=torch.bfloat16)
        ref_model.load_state_dict(sp_model.state_dict())
        assert sp_model.layers["0"].self_attn.attn_op is GPT_OSS_FLASH_SINK_ATTN
        assert ref_model.layers["0"].self_attn.attn_op is GPT_OSS_FLASH_SINK_ATTN

        ids = torch.randint(2, 64, (1, 24), device="cuda")
        ref_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        ref_model.train()
        ref_out = ref_model(seq_ctx=ref_ctx, loss_ctx=None).logits
        ref_loss = ref_out.float().square().mean()
        ref_loss.backward()

        sp_mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        sp_ctx = SequenceContext.from_input_ids((ids,), device="cuda").split(sp_mesh)
        sp_model.train()
        sp_out = sp_model(seq_ctx=sp_ctx, loss_ctx=None).logits
        gathered = [torch.empty_like(sp_out) for _ in range(2)]
        dist.all_gather(gathered, sp_out.contiguous(), group=sp_mesh.get_group())
        full_sp_out = torch.cat(gathered, dim=1)
        torch.testing.assert_close(full_sp_out, ref_out, rtol=2e-2, atol=2e-2)

        # 与 ref_out.square().mean() 等价的本地分子目标，反向得到完整目标对本地分片的精确梯度
        local_loss = sp_out.float().square().sum() / ref_out.numel()
        local_loss.backward()
        for name, p in sp_model.named_parameters():
            if name.endswith("self_attn.sinks"):
                ref_grad = dict(ref_model.named_parameters())[name].grad
                assert p.grad is not None
                local_g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad.detach().clone()
                dist.all_reduce(local_g, op=dist.ReduceOp.SUM)
                assert ref_grad.norm() > 0
                rel_err = (local_g - ref_grad).norm() / ref_grad.norm()
                assert rel_err < 2e-2, f"sinks grad relative error {rel_err.item()} >= 2e-2"

    @property
    def world_size(self) -> int:
        return 2
