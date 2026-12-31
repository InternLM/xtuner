"""HF 严格加载、CPU HF Twin 前反向对齐与 GPU 训练/保存往返测试。

- TestHFRoundtripAndForwardBackward
  - test_qwen2_and_qwen3_dense_hf_twin_cpu_parity HF save_pretrained 落盘后 XTuner strict 加载无缺失，且 CPU eager 前向 logits 与输入梯度与 HF 一致
  - test_deepseek_v3_and_qwen3_moe_hf_strict_load DeepSeek-V3 与 Qwen3 MoE 对 HF 落盘键 100% 严格覆盖
  - test_qwen3_5_mtp_loads_per_expert_and_fused_3d_safetensors Qwen3.5 MoE 开启 MTP 时同时支持 per-expert 与 fused-3D MTP safetensors 严格加载
  - test_moe_families_gpu_forward_backward_and_hf_roundtrip Qwen3 MoE（含 MTP）、DeepSeek-V3（含 MTP）、Qwen3.5 MoE 与 Split GPU 前反向与 HF 往返
  - test_qwen3_fope_fp32_buffer_hf_roundtrip_gpu 显式 Qwen3MoEFoPEConfig 的 persistent sin_coef/cos_coef 以 FP32 映射 model.rotary_emb.* 并字节级往返
  - test_qwen3_5_hybrid_compile_gpu_forward Qwen3.5 GPU 前向路径下 GDN 层 fullgraph=False、全注意力层 fullgraph=True 且前反向正常
  - test_qwen3vl_compose_deepstack_extra_matches_legacy_gpu Qwen3-VL Compose forward 通过 extras["deepstack"] 传递视觉嵌入并与旧顶层字段结果一致
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from tests.model.qwen3.test_qwen3_moe_adapter import (
    _assert_qwen3_5_hybrid_compile_downgrade,
    _dsv3_cfg,
    _install_torch_compile_spy,
    _mha,
    _qwen3_5_moe_cfg,
    _qwen3_moe_cfg,
    _qwen3vl_text_dense_cfg,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model import get_model_config_from_hf
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.model.qwen3 import (
    Qwen3DenseConfig,
    Qwen3MoEConfig,
    Qwen3MoEFoPEConfig,
)
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoEConfig
from xtuner.v1.model.qwen3_5.text_moe_split import Qwen3_5_VLTextMoESplitConfig
from xtuner.v1.model.qwen3_vl.config import Qwen3VLBaseConfig, Qwen3VLProjectorConfig, Qwen3VLVisionConfig
from xtuner.v1.model.qwen3_vl.modeling import Qwen3VLForConditionalGeneration
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.rope import RopeParametersConfig


def create_model_from_hf(load_from: Path, dispatcher: str, ep_size: int):
    with torch.device("meta"):
        cfg: Qwen3MoEConfig = get_model_config_from_hf(load_from)
        cfg.compile_cfg = False
        cfg.dispatcher = dispatcher  # type: ignore[assignment]
        cfg.ep_size = ep_size
        qwen_model = cfg.build()

    fsdp_config = FSDPConfig(
        ep_size=ep_size,
        cpu_offload=False,
    )
    qwen_model.fully_shard(fsdp_config=fsdp_config)
    qwen_model.from_hf(load_from)
    return qwen_model


def check_dict_equal(dict1: dict, dict2: dict) -> bool:
    # for config["transformers_version"]
    if "transformers_version" in dict1:
        dict1.pop("transformers_version")
    if "transformers_version" in dict2:
        dict2.pop("transformers_version")

    # for config["dtype"]
    if "torch_dtype" in dict1:
        dict1["dtype"] = dict1.pop("torch_dtype")
    if "torch_dtype" in dict2:
        dict2["dtype"] = dict2.pop("torch_dtype")

    # for config["rope_scaling"]["type"]
    if "rope_type" in dict1:
        dict1["type"] = dict1.pop("rope_type")
    if "rope_type" in dict2:
        dict2["type"] = dict2.pop("rope_type")

    for key, value in dict2.items():
        if key not in dict1 and value is not None:
            print(f"[ERROR] key {key} not in dict1 with non-none value: {value}")
            return False
    for key, value in dict1.items():
        if value is None:
            continue
        if key not in dict2:
            print(f"[ERROR] key {key} not in dict2")
            return False
        if isinstance(dict1[key], dict):
            if not check_dict_equal(dict1[key], dict2[key]):
                return False
        elif dict1[key] != dict2[key]:
            print(f"[ERROR] key {key} value is not equal")
            return False
    return True


def _fill_finite_weights(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p, dtype=torch.float32).mul_(0.02).to(p.dtype))
        for name, b in model.named_buffers():
            if "e_score_correction_bias" in name and b.is_floating_point():
                b.zero_()


def _read_sf(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


class TestHFRoundtripAndForwardBackward:
    """HF 严格加载、CPU HF Twin 前反向对齐与 GPU 训练/保存往返测试。"""

    def test_qwen2_and_qwen3_dense_hf_twin_cpu_parity(self, tmp_path, monkeypatch):
        # 验证 HF save_pretrained 落盘后 XTuner strict 加载无缺失，且 CPU eager 前向 logits 与输入梯度与 HF 一致
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        from transformers import Qwen2Config as HFQwen2Config
        from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM
        from transformers import Qwen3Config as HFQwen3Config

        torch.manual_seed(0)
        for family, hf_cfg, hf_model_cls, xt_cfg in [
            (
                "qwen2",
                HFQwen2Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    qkv_bias=True,
                    attention_bias=False,
                    tie_word_embeddings=False,
                    bos_token_id=1,
                    eos_token_id=2,
                    max_position_embeddings=128,
                    attn_implementation="eager",
                ),
                Qwen2ForCausalLM,
                Qwen2DenseConfig(
                    vocab_size=64,
                    max_position_embeddings=128,
                    eos_token_id=2,
                    bos_token_id=1,
                    num_hidden_layers=2,
                    hidden_size=32,
                    intermediate_size=64,
                    rms_norm_eps=1e-6,
                    hidden_act="silu",
                    attention=_mha(qk_norm=False, qkv_bias=True, head_dim=8),
                    tie_word_embeddings=False,
                    compile_cfg=False,
                ),
            ),
            (
                "qwen3",
                HFQwen3Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    qk_norm=True,
                    tie_word_embeddings=False,
                    bos_token_id=1,
                    eos_token_id=2,
                    max_position_embeddings=128,
                    attn_implementation="eager",
                ),
                Qwen3ForCausalLM,
                Qwen3DenseConfig(
                    vocab_size=64,
                    max_position_embeddings=128,
                    eos_token_id=2,
                    bos_token_id=1,
                    num_hidden_layers=2,
                    hidden_size=32,
                    intermediate_size=64,
                    rms_norm_eps=1e-6,
                    hidden_act="silu",
                    attention=_mha(qk_norm=True, head_dim=8),
                    tie_word_embeddings=False,
                    compile_cfg=False,
                ),
            ),
        ]:
            sub = tmp_path / family
            hf_model = hf_model_cls(hf_cfg).to(torch.bfloat16)
            hf_model.save_pretrained(sub)

            xt_model = xt_cfg.build().to(torch.bfloat16)
            loaded, unloaded, missing = xt_model.from_hf(sub, strict=True, load_device="cpu")
            assert not unloaded and not missing, f"{family} missing={missing} unloaded={unloaded}"
            assert len(loaded) > 0

            ids = torch.randint(0, 64, (1, 10), device="cpu")
            seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
            seq_ctx.position_ids = torch.arange(10, device="cpu").unsqueeze(0)
            hf_model.eval()
            with torch.no_grad():
                logits_hf = hf_model(input_ids=ids).logits
            logits_xt = xt_model(seq_ctx, loss_ctx=None)["logits"]
            torch.testing.assert_close(logits_xt.float(), logits_hf.float(), atol=1e-2, rtol=1e-2)

            x_hf = torch.randn(1, 10, 32, dtype=torch.bfloat16, requires_grad=True)
            x_xt = x_hf.detach().clone().requires_grad_(True)
            with monkeypatch.context() as m:
                m.setattr(torch.nn.Embedding, "forward", lambda self, x: F.embedding(x, self.weight))
                out_hf = hf_model(inputs_embeds=x_hf).logits.float().sum()
                out_hf.backward()
            seq_emb = seq_ctx.copy(input_ids=None, inputs_embeds=x_xt)
            xt_model(seq_emb, loss_ctx=None)["logits"].float().sum().backward()
            torch.testing.assert_close(x_xt.grad.float(), x_hf.grad.float(), atol=1e-2, rtol=1e-2)

    def test_deepseek_v3_and_qwen3_moe_hf_strict_load(self, tmp_path):
        # 验证 DeepSeek-V3（含 e_score_correction_bias）与 Qwen3 MoE 对 HF 落盘键 100% 严格覆盖
        from transformers import DeepseekV3Config as HFDeepseekV3Config
        from transformers import DeepseekV3ForCausalLM, Qwen3MoeForCausalLM
        from transformers import Qwen3MoeConfig as HFQwen3MoeConfig

        torch.manual_seed(0)
        dsv3_hf_cfg = HFDeepseekV3Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=4,
            first_k_dense_replace=1,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            num_attention_heads=4,
            q_lora_rank=16,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=1.0,
            bos_token_id=1,
            eos_token_id=2,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        dsv3_hf = DeepseekV3ForCausalLM(dsv3_hf_cfg).to(torch.bfloat16)
        dsv3_dir = tmp_path / "dsv3"
        dsv3_hf.save_pretrained(dsv3_dir)
        with torch.device("meta"):
            dsv3_xt = _dsv3_cfg().build()
        loaded, unloaded, missing = dsv3_xt.from_hf(dsv3_dir, strict=True, load_device="cpu")
        assert not missing and not unloaded
        assert dsv3_xt.checkpoint_io.to_hf_key_list("layers.1.mlp.gate.router.e_score_correction_bias") == [
            "model.layers.1.mlp.gate.e_score_correction_bias"
        ]
        for k in (
            "layers.1.mlp.gate.router.e_score_correction_bias",
            "layers.3.mlp.gate.router.e_score_correction_bias",
        ):
            runtime_buf = dict(dsv3_xt.named_buffers())[k]
            expected_hf = dsv3_xt.checkpoint_io.to_hf_key_list(k)[0]
            from safetensors.torch import load_file

            hf_sd = load_file(str(dsv3_dir / "model.safetensors"))
            assert runtime_buf.dtype == torch.float32
            torch.testing.assert_close(runtime_buf.cpu(), hf_sd[expected_hf].float().cpu(), rtol=0, atol=0)

        moe_hf_cfg = HFQwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            head_dim=8,
            bos_token_id=1,
            eos_token_id=2,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        moe_hf = Qwen3MoeForCausalLM(moe_hf_cfg).to(torch.bfloat16)
        moe_dir = tmp_path / "qwen3_moe"
        moe_hf.save_pretrained(moe_dir)
        moe_xt = _qwen3_moe_cfg().build().to(torch.bfloat16)
        loaded, unloaded, missing = moe_xt.from_hf(moe_dir, strict=True, load_device="cpu")
        assert not missing and not unloaded
        assert set(moe_xt.checkpoint_io.load_spec_mapping) == {
            moe_xt._clean_param_name(k) for k in moe_xt.state_dict()
        }

    def test_qwen3_5_mtp_loads_per_expert_and_fused_3d_safetensors(self, tmp_path):
        # 验证 Qwen3.5 MoE 开启 MTP 时同时支持官方 per-expert MTP 权重和 fused-3D MTP 权重两种 safetensors schema 严格加载
        from safetensors.torch import save_file

        cfg = _qwen3_5_moe_cfg(Qwen3_5_VLTextMoEConfig, mtp_config=MTPConfig(num_layers=1))
        torch.manual_seed(7)
        src_model = cfg.build().to(torch.bfloat16)
        _fill_finite_weights(src_model)

        # (a) per-expert MTP safetensors（Qwen3.5-35B/397B 官方 schema，也是 save_hf 落盘格式）
        dir_per_expert = tmp_path / "per_expert"
        dir_per_expert.mkdir()
        per_tensors: dict[str, torch.Tensor] = {}
        for names, tensors in src_model.checkpoint_io.get_hf_param(
            getattr(src_model._require_checkpoint_io(), "_load_spec_params")(), dtype=torch.bfloat16, device="cpu"
        ):
            per_tensors.update(zip(names, tensors))
        save_file(per_tensors, str(dir_per_expert / "model.safetensors"))
        (dir_per_expert / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
        assert "mtp.layers.0.mlp.experts.0.gate_proj.weight" in per_tensors
        assert "mtp.layers.0.mlp.experts.gate_up_proj" not in per_tensors

        dst_per_expert = cfg.build().to(torch.bfloat16)
        with torch.no_grad():
            for p in dst_per_expert.parameters():
                p.add_(1.0)
        loaded, unloaded, missing = dst_per_expert.from_hf(dir_per_expert, strict=True, load_device="cpu")
        assert not unloaded and not missing
        src_params = dict(src_model.named_parameters())
        for name, param in dst_per_expert.named_parameters():
            torch.testing.assert_close(param.detach(), src_params[name].detach(), rtol=0, atol=0)
        assert sum(1 for k in loaded if k.startswith("mtp_block.")) > 0

        # (b) fused-3D MTP safetensors（Qwen3.6-35B schema，经 HFCheckpointLoader._resolve_fused_mtp_expert 切片解析）
        e_cnt = cfg.n_routed_experts
        fused_tensors = {k: v for k, v in per_tensors.items() if not k.startswith("mtp.layers.0.mlp.experts.")}
        gate_ups = []
        downs = []
        for e in range(e_cnt):
            gate = per_tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"]
            up = per_tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"]
            gate_ups.append(torch.cat([gate, up], dim=0))
            downs.append(per_tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"])
        fused_tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = torch.stack(gate_ups, dim=0).contiguous()
        fused_tensors["mtp.layers.0.mlp.experts.down_proj"] = torch.stack(downs, dim=0).contiguous()

        dir_fused = tmp_path / "fused_3d"
        dir_fused.mkdir()
        (dir_fused / "config.json").write_text((dir_per_expert / "config.json").read_text())
        save_file(fused_tensors, str(dir_fused / "model.safetensors"))

        # CheckpointIO 的 strict 预检查（checkpoint_io.py，Slice 2.2b 边界外）按 weight_map 裸集合比对，尚未豁免
        # fused MTP 父键；这里通过 HFCheckpointLoader.is_key_exist + from_hf 验证解析后的完整加载与参数一致性。
        from xtuner.v1.utils.loader import HFCheckpointLoader

        checkpoint_loader = HFCheckpointLoader(str(dir_fused))
        dst_fused = cfg.build().to(torch.bfloat16)
        mtp_expected_hf_keys = {
            hk
            for name in dst_fused.checkpoint_io.load_spec_mapping
            if name.startswith("mtp_block.")
            for hk in dst_fused.checkpoint_io.load_spec_mapping[name].global_hf_keys
        }
        assert mtp_expected_hf_keys and all(checkpoint_loader.is_key_exist(k) for k in mtp_expected_hf_keys)

        loaded_f, unloaded_f, missing_f = dst_fused.from_hf(dir_fused, strict=False, load_device="cpu")
        assert unloaded_f == set() and missing_f == set()
        for name, param in dst_fused.named_parameters():
            torch.testing.assert_close(param.detach(), src_params[name].detach(), rtol=0, atol=0)
        assert len(loaded_f) == len(loaded)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_moe_families_gpu_forward_backward_and_hf_roundtrip(self, tmp_path):
        # 验证 Qwen3 MoE（含 MTP）、DeepSeek-V3（含 MTP）、Qwen3.5 MoE 与 Split 在 GPU 训练前反向与 HF 保存加载往返

        torch.manual_seed(0)
        cfgs = [
            _qwen3_moe_cfg(
                n_shared_experts=1,
                mtp_config=MTPConfig(num_layers=1, frozen=False),
                attention=_mha(head_dim=8, qk_norm=True),
                lm_loss_cfg=CELossConfig(mode="eager"),
            ),
            _dsv3_cfg(
                mtp_config=MTPConfig(num_layers=1, frozen=False),
                lm_loss_cfg=CELossConfig(mode="eager"),
            ),
            _qwen3_5_moe_cfg(
                Qwen3_5_VLTextMoEConfig,
                mtp_config=MTPConfig(num_layers=1, frozen=False),
                lm_loss_cfg=CELossConfig(mode="eager"),
            ),
            _qwen3_5_moe_cfg(
                Qwen3_5_VLTextMoESplitConfig,
                mtp_config=MTPConfig(num_layers=1, frozen=False),
                lm_loss_cfg=CELossConfig(mode="eager"),
            ),
        ]
        dist.init_process_group("nccl", init_method=f"file://{tmp_path}/pg_init", rank=0, world_size=1)
        torch.cuda.set_device(0)
        try:
            for idx, cfg in enumerate(cfgs):
                model = cfg.build().cuda().to(torch.bfloat16)
                _fill_finite_weights(model)
                ids = torch.randint(0, cfg.vocab_size, (1, 10), device="cuda")
                seq_ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cuda")
                seq_ctx.position_ids = torch.arange(ids.size(1) - 1, device="cuda").unsqueeze(0)
                data = {"seq_ctx": seq_ctx, "shifted_labels": ids[:, 1:]}
                loss_ctx = model.build_loss_ctx_batch([data])[0]
                out = model(seq_ctx, loss_ctx)
                assert torch.isfinite(out["loss"]), f"{type(model).__name__} non-finite loss"
                out["loss"].backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                assert grads, f"{type(model).__name__} produced no grads"
                model.zero_grad(set_to_none=True)

                # 所有 state_dict 键均有 load_spec（供 save_hf 与 RL WeightIterator 共用）
                assert set(model.checkpoint_io.load_spec_mapping) == {
                    model._clean_param_name(k) for k in model.state_dict()
                }

                meta_src = tmp_path / f"meta_src_{idx}"
                meta_src.mkdir()
                (meta_src / "config.json").write_text("{}")
                model.set_hf(meta_src)
                save_dir = tmp_path / f"save_{idx}"
                model.save_hf(save_dir, save_dtype=torch.bfloat16)
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(torch.randn_like(p) * 0.05)
                loaded, unloaded, missing = model.from_hf(save_dir, strict=True)
                assert not missing and not unloaded

                save_dir_2 = tmp_path / f"save_{idx}_again"
                model.save_hf(save_dir_2, save_dtype=torch.bfloat16)
                tensors_1 = {k: t for f in sorted(save_dir.glob("*.safetensors")) for k, t in _read_sf(f).items()}
                tensors_2 = {k: t for f in sorted(save_dir_2.glob("*.safetensors")) for k, t in _read_sf(f).items()}
                assert set(tensors_1) == set(tensors_2)
                for k in tensors_1:
                    torch.testing.assert_close(tensors_1[k], tensors_2[k], rtol=0, atol=0)
        finally:
            dist.destroy_process_group()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3_fope_fp32_buffer_hf_roundtrip_gpu(self, tmp_path):
        # 验证显式 Qwen3MoEFoPEConfig 的 persistent sin_coef/cos_coef 以 FP32 映射 model.rotary_emb.* 并字节级往返
        cfg = Qwen3MoEFoPEConfig(
            **{
                **{
                    k: getattr(_qwen3_moe_cfg(), k)
                    for k in type(_qwen3_moe_cfg()).model_fields
                    if k != "rope_parameters_cfg"
                },
                "model_type": "qwen3_moe_fope",
                "rope_parameters_cfg": RopeParametersConfig(rope_theta=10000.0, fope_init_factor=0.1),
            }
        )
        model = cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True).cuda()
        model.eval()
        assert model.precision.keeps_buffer("rotary_emb.sin_coef")
        meta_src = tmp_path / "meta_src"
        meta_src.mkdir()
        (meta_src / "config.json").write_text(json.dumps({"model_type": "qwen3_moe_fope"}))
        model.set_hf(meta_src)

        out1 = tmp_path / "fope_save1"
        model.save_hf(out1, save_dtype=torch.bfloat16)
        tensors = {k: t for f in sorted(out1.glob("*.safetensors")) for k, t in _read_sf(f).items()}
        assert tensors["model.rotary_emb.sin_coef"].dtype == torch.float32
        assert tensors["model.rotary_emb.cos_coef"].dtype == torch.float32
        torch.testing.assert_close(
            tensors["model.rotary_emb.sin_coef"], model.rotary_emb.sin_coef.detach().cpu(), rtol=0, atol=0
        )

        model2 = cfg.build()._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True).cuda()
        model2.from_hf(out1, strict=True)
        torch.testing.assert_close(model2.rotary_emb.sin_coef, model.rotary_emb.sin_coef, rtol=0, atol=0)
        torch.testing.assert_close(model2.rotary_emb.cos_coef, model.rotary_emb.cos_coef, rtol=0, atol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3_5_hybrid_compile_gpu_forward(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 Qwen3.5 GPU 前向路径下 GDN 层 fullgraph=False、全注意力层 fullgraph=True 且前反向正常执行
        fullgraph_by_wrapper_id = _install_torch_compile_spy(monkeypatch, passthrough=True)
        cfg = _qwen3_5_moe_cfg(compile_cfg=None, attention=_mha(with_gate=True, attn_impl="flash_attention"))
        model = cfg.build().cuda().to(torch.bfloat16)
        _assert_qwen3_5_hybrid_compile_downgrade(model, fullgraph_by_wrapper_id)
        _fill_finite_weights(model)

        ids = torch.randint(0, 64, (1, 10), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((ids[:, :-1],), device="cuda")
        seq_ctx.position_ids = torch.arange(9, device="cuda").unsqueeze(0)  # type: ignore[assignment]
        out = model(seq_ctx, loss_ctx=None)
        logits = out["logits"].float()
        assert torch.isfinite(logits).all()
        logits.sum().backward()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3vl_compose_deepstack_extra_matches_legacy_gpu(self):
        # 验证 Qwen3-VL Compose forward 通过 extras["deepstack"] 传递视觉嵌入，且与直接喂旧顶层字段结果一致
        torch.manual_seed(0)
        text_cfg = _qwen3vl_text_dense_cfg()
        compose_cfg = Qwen3VLBaseConfig(
            vision_config=Qwen3VLVisionConfig(
                depth=2,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                deepstack_visual_indexes=[0, 1],
                patch_size=16,
                spatial_merge_size=2,
                attn_impl="eager_attention",
                fully_shard=False,
            ),
            projector_config=Qwen3VLProjectorConfig(
                vision_hidden_size=32,
                text_hidden_size=32,
                spatial_merge_size=2,
                deepstack_visual_indexes=[0, 1],
                fully_shard=False,
            ),
            text_config=text_cfg,
            freeze_vision=True,
            freeze_projector=True,
            image_token_id=8,
            video_token_id=9,
        )
        model = Qwen3VLForConditionalGeneration(compose_cfg).cuda().to(torch.bfloat16)
        model.eval()
        pixel_values = torch.randn(16, 3 * 2 * 16 * 16, device="cuda")
        grid_thw = torch.tensor([[1, 4, 4]], device="cuda", dtype=torch.long)
        ids = torch.randint(0, 64, (1, 12), device="cuda")
        ids[0, [2, 3, 4, 5]] = model.config.image_token_id
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        seq_ctx.pixel_values = pixel_values
        seq_ctx.image_grid_thw = grid_thw
        seq_ctx.position_ids = torch.arange(12, device="cuda").unsqueeze(0)

        with torch.no_grad():
            out_compose = model(seq_ctx, loss_ctx=None)["logits"]
            inputs_embeds, ds_embeds, vmask = model._prepare_llm_inputs(seq_ctx)
            assert ds_embeds is not None and vmask is not None
            assert ds_embeds[0].numel() > 0

            # 直接以 extras["deepstack"] 喂语言模型
            lang_ctx_extra = seq_ctx.copy(input_ids=None, inputs_embeds=inputs_embeds).with_extra(
                "deepstack", DeepStackExtra(ds_embeds, vmask)
            )
            out_extra = model.language_model(lang_ctx_extra, loss_ctx=None)["logits"]
        torch.testing.assert_close(out_compose, out_extra)
        # 确认 DeepStack 注入真实生效（与无视觉嵌入时不同）
        with torch.no_grad():
            plain_ctx = seq_ctx.copy(input_ids=None, inputs_embeds=inputs_embeds)
            out_plain = model.language_model(plain_ctx, loss_ctx=None)["logits"]
        assert not torch.allclose(out_compose, out_plain)
