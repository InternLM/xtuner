"""Qwen2/Qwen3/Qwen3.5/Qwen3-VL 层结构、Post-3B 运行时键与声明式 HF 权重映射适配器测试。

- TestPost3BLayerAndWeightMapping
  - test_qwen2_and_qwen3_dense_layers_and_adapters Qwen2/Qwen3 Dense 使用 StandardDecoderLayer + DenseMLP，qkv_bias 与 tie_word_embeddings 映射正确
  - test_qwen3_moe_and_fope_mapping Qwen3 MoE 专家展开为 per-expert 键，FoPE 的 rotary_emb.sin_coef/cos_coef 映射到 model.rotary_emb.*
  - test_deepseek_v3_layers_bias_and_mtp_mapping DeepSeek-V3 前 k 层 DenseMLP、其余 MoEFFN、FP32 纠正偏置落盘键与 MTP append_after_backbone 键
  - test_qwen3vl_text_adapters_and_deepstack_hooks Qwen3-VL 文本塔前缀、MoE 3D 专家张量转置双向还原、DeepStackExtra 与旧顶层字段结果一致
  - test_qwen3vl_compose_drops_stale_deepstack_on_text_fallback _prepare_llm_inputs 返回 (inputs_embeds, None, None) 时 Compose forward 剥离陈旧 deepstack
  - test_qwen3_5_adapters_and_compile_targets Qwen3.5 Dense/MoE/Split 的 linear_attn、stacked/split 专家与偏置、MTP 键映射及默认编译目标降级
  - test_intern_s1_and_internvl_key_mapping_compat Qwen3Dense 适配器与 InternS1/InternVL 声明式 hf_key_mapping 使语言塔键落到真实权重前缀
"""

from __future__ import annotations

from types import MethodType
from typing import cast

import pytest
import torch

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.deepseek_v3 import DeepSeekV3, DeepSeekV3Config
from xtuner.v1.model.hf.checkpoint_io import CheckpointIO
from xtuner.v1.model.qwen2 import Qwen2Dense, Qwen2DenseConfig
from xtuner.v1.model.qwen3 import (
    Qwen3Dense,
    Qwen3DenseConfig,
    Qwen3MoE,
    Qwen3MoEConfig,
    Qwen3MoEFoPEConfig,
)
from xtuner.v1.model.qwen3_5.text_dense import Qwen3_5_VLTextDense, Qwen3_5_VLTextDenseConfig
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoEConfig
from xtuner.v1.model.qwen3_5.text_moe_split import Qwen3_5_VLTextMoESplitConfig
from xtuner.v1.model.qwen3_vl.modeling import Qwen3VLForConditionalGeneration
from xtuner.v1.model.qwen3_vl.text_dense import Qwen3VLDeepStackHooks, Qwen3VLTextDense, Qwen3VLTextDense2BConfig
from xtuner.v1.model.qwen3_vl.text_moe import Qwen3VLTextMoE, Qwen3VLTextMoE30BA3Config
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig, MLAConfig
from xtuner.v1.module.decoder_layer import DenseMLP, MoEFFN, StandardDecoderLayer
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


def _mha(**overrides):
    kwargs = dict(
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        qk_norm=True,
        attn_impl="eager_attention",
    )
    kwargs.update(overrides)
    return MHAConfig(**kwargs)


def _greedy_router():
    return GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0)


def _noaux_router():
    return NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        router_scaling_factor=1.0,
    )


def _gdn():
    return GatedDeltaNetConfig(
        num_value_heads=4,
        num_key_heads=4,
        key_head_dim=16,
        value_head_dim=16,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )


def _qwen3_5_dense_cfg(**overrides) -> Qwen3_5_VLTextDenseConfig:
    kwargs = dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(with_gate=True),
        linear_attention=_gdn(),
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[2, 2, 2],
            partial_rotary_factor=0.5,
        ),
        compile_cfg=False,
    )
    kwargs.update(overrides)
    return Qwen3_5_VLTextDenseConfig(**kwargs)


def _qwen3_5_moe_cfg(cls=Qwen3_5_VLTextMoEConfig, **overrides):
    kwargs = dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(with_gate=True),
        linear_attention=_gdn(),
        router=_greedy_router(),
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[2, 2, 2],
            partial_rotary_factor=0.5,
        ),
        compile_cfg=False,
    )
    kwargs.update(overrides)
    return cls(**kwargs)


def _dsv3_cfg(**overrides) -> DeepSeekV3Config:
    kwargs = dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MLAConfig(
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            head_dim=16,
            num_attention_heads=4,
        ),
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0, rope_type="default"),
        router=_noaux_router(),
        compile_cfg=False,
    )
    kwargs.update(overrides)
    return DeepSeekV3Config(**kwargs)


def _qwen3_moe_cfg(**overrides) -> Qwen3MoEConfig:
    kwargs = dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(head_dim=8),
        router=_greedy_router(),
        compile_cfg=False,
    )
    kwargs.update(overrides)
    return Qwen3MoEConfig(**kwargs)


def _qwen3vl_text_dense_cfg() -> Qwen3VLTextDense2BConfig:
    return Qwen3VLTextDense2BConfig(
        vocab_size=64,
        max_position_embeddings=128,
        num_hidden_layers=4,
        hidden_size=32,
        intermediate_size=64,
        attention=_mha(head_dim=8),
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0, rope_type="default"),
        compile_cfg=False,
    )


def _install_torch_compile_spy(monkeypatch: pytest.MonkeyPatch, *, passthrough: bool = False) -> dict[int, bool]:
    """Patch torch.compile to record fullgraph per wrapper, optionally
    delegating to real torch.compile."""
    from xtuner.v1.model.core.runtime_compile import clear_compiled_method_cache

    clear_compiled_method_cache()
    fullgraph_by_wrapper_id: dict[int, bool] = {}
    real_compile = torch.compile

    def spy_compile(fn, **kwargs):
        fullgraph = bool(kwargs.get("fullgraph", False))
        if passthrough:
            wrapped = real_compile(fn, **kwargs)
        else:

            def wrapped(*args, **kw):
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}
        fullgraph_by_wrapper_id[id(wrapped)] = fullgraph
        return wrapped

    monkeypatch.setattr(torch, "compile", spy_compile)
    return fullgraph_by_wrapper_id


def _assert_qwen3_5_hybrid_compile_downgrade(model, fullgraph_by_wrapper_id: dict[int, bool]) -> None:
    flags: dict[int, bool] = {}
    for idx, layer in model.layers.items():
        bound = layer.__dict__.get("_before_mlp")
        assert isinstance(bound, MethodType)
        fullgraph = fullgraph_by_wrapper_id.get(id(bound.__func__))
        assert fullgraph is not None, f"layer {idx} _before_mlp was not compiled through torch.compile spy"
        flags[int(idx)] = fullgraph
    assert flags == {0: False, 1: False, 2: False, 3: True}, f"unexpected hybrid compile flags: {flags}"


def _qwen3vl_moe_cfg(**overrides) -> Qwen3VLTextMoE30BA3Config:
    kwargs = dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=4,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(head_dim=8),
        router=_greedy_router(),
        compile_cfg=False,
    )
    kwargs.update(overrides)
    return Qwen3VLTextMoE30BA3Config(**kwargs)


def _run_stack_hooks(hooks: Qwen3VLDeepStackHooks, hidden: torch.Tensor, seq_ctx: SequenceContext) -> torch.Tensor:
    h, meta, carry, acc = hooks.before_stack(hidden, seq_ctx)
    from xtuner.v1.module.decoder_layer import LayerForwardOutput

    for layer_idx in range(2):
        h, carry = hooks.on_layer_end(layer_idx, h, LayerForwardOutput(h), meta, carry, acc)
    return h


class TestPost3BLayerAndWeightMapping:
    """迁移模型的层结构、Post-3B 运行时键与声明式 HF 权重映射测试。"""

    def test_qwen2_and_qwen3_dense_layers_and_adapters(self):
        # 验证 Qwen2/Qwen3 Dense 全部使用 StandardDecoderLayer + DenseMLP，且 qkv_bias 与 tie_word_embeddings 映射正确
        with torch.device("meta"):
            q2 = Qwen2DenseConfig(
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
            ).build()
            q3 = Qwen3DenseConfig(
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
                tie_word_embeddings=True,
                compile_cfg=False,
            ).build()

        assert isinstance(q2, Qwen2Dense) and isinstance(q3, Qwen3Dense)
        for model in (q2, q3):
            assert all(isinstance(layer, StandardDecoderLayer) for layer in model.layers.values())
            assert all(isinstance(layer.mlp, DenseMLP) for layer in model.layers.values())
            runtime_keys = set(model.state_dict())
            assert "layers.0.mlp.gate_proj.weight" in runtime_keys
            assert not any(k.startswith("layers.0.experts") for k in runtime_keys)
            assert model.checkpoint_io.to_hf_key_list("layers.0.mlp.gate_proj.weight") == [
                "model.layers.0.mlp.gate_proj.weight"
            ]

        assert "layers.0.self_attn.q_proj.bias" in q2.state_dict()
        assert q2.checkpoint_io.to_hf_key_list("layers.0.self_attn.q_proj.bias") == [
            "model.layers.0.self_attn.q_proj.bias"
        ]
        assert q2.checkpoint_io.to_hf_key_list("lm_head.weight") == ["lm_head.weight"]
        assert q3.checkpoint_io.to_hf_key_list("lm_head.weight") == ["model.embed_tokens.weight"]

    def test_qwen3_moe_and_fope_mapping(self):
        # 验证 Qwen3 MoE 专家展开为 per-expert 键，FoPE 的 rotary_emb.sin_coef/cos_coef 映射到 model.rotary_emb.*
        with torch.device("meta"):
            moe = _qwen3_moe_cfg().build()
        assert isinstance(moe, Qwen3MoE)
        assert isinstance(moe.layers["0"].mlp, MoEFFN)
        assert moe.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            f"model.layers.0.mlp.experts.{i}.{p}.weight" for i in range(4) for p in ("gate_proj", "up_proj")
        ]
        assert moe.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w2.weight") == [
            f"model.layers.0.mlp.experts.{i}.down_proj.weight" for i in range(4)
        ]
        assert moe.checkpoint_io.to_hf_key_list("layers.0.mlp.gate.weight") == ["model.layers.0.mlp.gate.weight"]

        with torch.device("meta"):
            moe_base = _qwen3_moe_cfg()
            fope = Qwen3MoEFoPEConfig(
                **{k: getattr(moe_base, k) for k in type(moe_base).model_fields if k != "model_type"},
                model_type="qwen3_moe_fope",
            ).build()
        assert isinstance(fope, Qwen3MoE)
        assert fope.checkpoint_io.to_hf_key_list("rotary_emb.sin_coef") == ["model.rotary_emb.sin_coef"]
        assert fope.checkpoint_io.to_hf_key_list("rotary_emb.cos_coef") == ["model.rotary_emb.cos_coef"]

    def test_deepseek_v3_layers_bias_and_mtp_mapping(self):
        # 验证 DeepSeek-V3 前 k 层 DenseMLP、其余 MoEFFN、FP32 纠正偏置落盘键与 MTP append_after_backbone 键
        cfg = _dsv3_cfg(mtp_config=MTPConfig(num_layers=1, frozen=True))
        with torch.device("meta"):
            model = cfg.build()
        assert isinstance(model, DeepSeekV3)
        assert isinstance(model.layers["0"].mlp, DenseMLP)
        assert isinstance(model.layers["1"].mlp, MoEFFN)
        assert isinstance(model.mtp_block.layers[0].decoder_layer, StandardDecoderLayer)
        assert isinstance(model.mtp_block.layers[0].decoder_layer.mlp, MoEFFN)

        bias_key = "layers.1.mlp.gate.router.e_score_correction_bias"
        assert model.checkpoint_io.to_hf_key_list(bias_key) == ["model.layers.1.mlp.gate.e_score_correction_bias"]
        assert model.precision.keeps_buffer(bias_key)
        assert model.precision.save_dtype(bias_key, torch.float32, is_buffer=True) == torch.float32
        assert model.checkpoint_io.to_hf_key_list("layers.1.mlp.shared_experts.gate_proj.weight") == [
            "model.layers.1.mlp.shared_experts.gate_proj.weight"
        ]
        assert model.checkpoint_io.to_hf_key_list("mtp_block.layers.0.enorm.weight") == ["model.layers.4.enorm.weight"]
        assert model.checkpoint_io.to_hf_key_list("mtp_block.layers.0.hnorm.weight") == ["model.layers.4.hnorm.weight"]
        assert model.checkpoint_io.to_hf_key_list("mtp_block.layers.0.eh_proj.weight") == [
            "model.layers.4.eh_proj.weight"
        ]
        assert model.checkpoint_io.to_hf_key_list("mtp_block.layers.0.final_layernorm.weight") == [
            "model.layers.4.shared_head.norm.weight"
        ]
        assert "model.layers.4.decoder_layer.mlp.experts.0.gate_proj.weight" not in model.checkpoint_io.to_hf_key_list(
            "mtp_block.layers.0.decoder_layer.mlp.experts.fused_w1w3.weight"
        )
        assert "model.layers.4.mlp.experts.0.gate_proj.weight" in model.checkpoint_io.to_hf_key_list(
            "mtp_block.layers.0.decoder_layer.mlp.experts.fused_w1w3.weight"
        )

    def test_qwen3vl_text_adapters_and_deepstack_hooks(self):
        # 验证 Qwen3-VL 文本塔前缀、MoE 3D 专家张量转置双向还原、DeepStackExtra 与旧顶层字段两条路径结果一致
        dense_cfg = _qwen3vl_text_dense_cfg()
        with torch.device("meta"):
            dense = dense_cfg.build()
        assert isinstance(dense, Qwen3VLTextDense)
        assert dense.checkpoint_io.to_hf_key_list("layers.0.mlp.gate_proj.weight") == [
            "model.language_model.layers.0.mlp.gate_proj.weight"
        ]
        assert dense.checkpoint_io.to_hf_key_list("norm.weight") == ["model.language_model.norm.weight"]

        with torch.device("meta"):
            vl_moe = _qwen3vl_moe_cfg().build()
        assert isinstance(vl_moe, Qwen3VLTextMoE)
        assert isinstance(vl_moe.layers["0"].mlp, MoEFFN)
        adapter = vl_moe.checkpoint_io.hf_weight_adapter
        gate_up_hf = vl_moe.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
        assert gate_up_hf == ["model.language_model.layers.0.mlp.experts.gate_up_proj"]

        torch.manual_seed(0)
        fused = torch.randn(32, 16)  # (E * 2I, H) with E=4, I=4, H=16
        fused_down = torch.randn(4 * 16, 4)  # (E * H, I)
        # 单 HF 键保存路径：传入完整 2D 张量并映射到 .mlp.experts.gate_up_proj
        saved_gu = adapter.param_to_safetensor(fused, "model.language_model.layers.0.mlp.experts.gate_up_proj")
        saved_down = adapter.param_to_safetensor(fused_down, "model.language_model.layers.0.mlp.experts.down_proj")
        assert saved_gu.shape == (4, 16, 8) and saved_down.shape == (4, 4, 16)
        back_fused = adapter.hf_tensor_to_canonical("layers.0.mlp.experts.fused_w1w3.weight", saved_gu)
        back_down = adapter.hf_tensor_to_canonical("layers.0.mlp.experts.fused_w2.weight", saved_down)
        torch.testing.assert_close(back_fused, fused)
        torch.testing.assert_close(back_down, fused_down)

        # DeepStack hooks：extras 与 legacy 顶层字段路径输出完全一致
        hidden = torch.randn(1, 6, 32)
        visual_embeds = [torch.randn(2, 32) for _ in range(2)]
        mask = torch.zeros(1, 6, dtype=torch.bool)
        mask[0, [1, 3]] = True
        hooks = Qwen3VLDeepStackHooks()
        seq_extras = SequenceContext.from_input_ids((torch.ones(1, 6, dtype=torch.long),), device="cpu").with_extra(
            "deepstack", DeepStackExtra(visual_embeds, mask)
        )
        seq_without_extra = SequenceContext(
            input_ids=torch.ones(1, 6, dtype=torch.long),
            cu_seq_lens_q=torch.tensor([0, 6], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, 6], dtype=torch.int32),
            max_length_q=6,
            max_length_k=6,
        )
        out_a = _run_stack_hooks(hooks, hidden, seq_extras)
        out_plain = _run_stack_hooks(hooks, hidden, seq_without_extra)
        torch.testing.assert_close(out_plain, hidden)
        expected = hidden.clone()
        expected[mask, :] += visual_embeds[0] + visual_embeds[1]
        torch.testing.assert_close(out_a, expected)

    def test_qwen3vl_compose_drops_stale_deepstack_on_text_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 _prepare_llm_inputs 返回 (inputs_embeds, None, None) 时 Compose forward 剥离陈旧 deepstack 并保留其他 extra
        import torch.nn as nn

        class _CaptureLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.received: list[SequenceContext] = []
                self.out = torch.zeros(1)

            def forward(self, seq_ctx: SequenceContext, loss_ctx: object = None) -> torch.Tensor:
                self.received.append(seq_ctx)
                return self.out

        model = object.__new__(Qwen3VLForConditionalGeneration)
        nn.Module.__init__(model)
        capture = _CaptureLM()
        model._modules["language_model"] = capture
        stale = DeepStackExtra([torch.ones(2, 32)], torch.ones(1, 6, dtype=torch.bool))

        embeds = torch.ones(1, 6, 32)

        def text_only_prepare(s: SequenceContext) -> tuple[torch.Tensor, None, None]:
            return embeds, None, None

        monkeypatch.setattr(model, "_prepare_llm_inputs", text_only_prepare)
        ids = torch.ones(1, 6, dtype=torch.long)
        ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device="cpu").with_extra(
            "deepstack", stale
        )
        model(ctx, loss_ctx=None)
        sent = capture.received[-1]
        assert sent.get_extra("deepstack", DeepStackExtra) is None
        assert sent.inputs_embeds is embeds and sent.input_ids is ctx.input_ids
        assert ctx.get_extra("deepstack", DeepStackExtra) is stale  # 源上下文不被原地修改

        # 有新 DeepStack 输出时替换而非叠加旧值
        new_ds = DeepStackExtra([torch.ones(3, 32)], torch.ones(1, 6, dtype=torch.bool))

        def with_ds_prepare(s: SequenceContext) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
            return embeds, list(new_ds.visual_embeds), new_ds.visual_pos_masks

        monkeypatch.setattr(model, "_prepare_llm_inputs", with_ds_prepare)
        model(ctx, loss_ctx=None)
        fresh = capture.received[-1].get_extra("deepstack", DeepStackExtra)
        assert fresh is not None and fresh is not stale and len(fresh.visual_embeds) == 1

    def test_qwen3_5_adapters_and_compile_targets(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 Qwen3.5 Dense/MoE/Split 的 linear_attn、stacked/split 专家与 stacked 偏置、MTP 键映射及默认编译目标降级
        with torch.device("meta"):
            d35 = _qwen3_5_dense_cfg().build()
        assert isinstance(d35, Qwen3_5_VLTextDense)
        assert type(d35.layers["0"].self_attn).__name__ == "GatedDeltaNet"
        assert type(d35.layers["3"].self_attn).__name__ == "MultiHeadAttention"
        cio = cast(CheckpointIO, d35.checkpoint_io)
        assert cio is not None
        assert cio.to_hf_key_list("layers.0.self_attn.in_proj_qkv.weight") == [
            "model.layers.0.linear_attn.in_proj_qkv.weight"
        ]
        assert cio.to_hf_key_list("layers.3.self_attn.q_proj.weight") == ["model.layers.3.self_attn.q_proj.weight"]
        assert set(d35.default_compile_cfg).isdisjoint(
            {
                "xtuner.v1.module.attention.gated_deltanet.GatedDeltaNet.forward",
                "xtuner.v1.module.decoder_layer.standard_decoder_layer.StandardDecoderLayer.forward",
            }
        )

        for moe_cls in (Qwen3_5_VLTextMoEConfig, Qwen3_5_VLTextMoESplitConfig):
            with torch.device("meta"):
                m = _qwen3_5_moe_cfg(moe_cls, mtp_config=MTPConfig(num_layers=1), moe_bias=True).build()
            assert m.layers["0"].mlp.gate.weight is not None
            assert type(m.mtp_block.layers[0].decoder_layer.self_attn).__name__ == "MultiHeadAttention"
            mtp_q = m.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight")
            assert mtp_q == ["mtp.layers.0.self_attn.q_proj.weight"]
            assert m.checkpoint_io.to_hf_key_list("layers.0.mlp.shared_experts.gate_proj.weight") == [
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
            ]
            assert m.checkpoint_io.to_hf_key_list("layers.0.mlp.shared_expert_gate.weight") == [
                "model.language_model.layers.0.mlp.shared_expert_gate.weight"
            ]
            bias_hf = m.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.bias")
            assert bias_hf == ["model.language_model.layers.0.mlp.experts.gate_up_proj_bias"]
            if moe_cls is Qwen3_5_VLTextMoEConfig:
                w_hf = m.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
                assert w_hf == ["model.language_model.layers.0.mlp.experts.gate_up_proj"]
            else:
                w_hf = m.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
                assert len(w_hf) == 8
                assert w_hf[0] == "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            mtp_w = m.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.mlp.experts.fused_w1w3.weight")
            assert mtp_w == [
                f"mtp.layers.0.mlp.experts.{e}.{p}.weight" for e in range(4) for p in ("gate_proj", "up_proj")
            ]
            mtp_down = m.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.mlp.experts.fused_w2.weight")
            assert mtp_down == [f"mtp.layers.0.mlp.experts.{e}.down_proj.weight" for e in range(4)]

        # CPU 下用 torch.compile spy 验证 ModuleCompiler 对 GDN 层自动降级 fullgraph=False、全注意力层保持 True
        fullgraph_by_wrapper_id = _install_torch_compile_spy(monkeypatch)
        m_cpu = _qwen3_5_moe_cfg(compile_cfg=None).build()
        _assert_qwen3_5_hybrid_compile_downgrade(m_cpu, fullgraph_by_wrapper_id)

    def test_intern_s1_and_internvl_key_mapping_compat(self):
        # 验证 Qwen3Dense 适配器与 InternS1/InternVL 声明式 hf_key_mapping 使语言塔键落到磁盘真实权重前缀
        dense_cfg = Qwen3DenseConfig(
            vocab_size=64,
            max_position_embeddings=128,
            eos_token_id=2,
            bos_token_id=1,
            num_hidden_layers=1,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention=_mha(head_dim=8),
            hf_key_mapping={r"^model.": "model.language_model."},
            compile_cfg=False,
        )
        s1_tower = dense_cfg.build()
        s1_keys = {k for spec in s1_tower.checkpoint_io.load_spec_mapping.values() for k in spec.global_hf_keys}
        assert "model.language_model.layers.0.mlp.gate_proj.weight" in s1_keys
        assert "model.language_model.norm.weight" in s1_keys
        assert "lm_head.weight" in s1_keys

        from xtuner.v1.model.internvl import InternVLBaseConfig

        internvl_cfg = InternVLBaseConfig.from_hf(
            {
                "model_type": "internvl",
                "image_token_id": 151671,
                "downsample_ratio": 0.5,
                "projector_hidden_act": "gelu",
                "vision_feature_layer": -1,
                "vision_config": {
                    "num_channels": 3,
                    "patch_size": 14,
                    "image_size": 16,
                    "hidden_size": 16,
                    "num_attention_heads": 2,
                    "intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "hidden_act": "gelu",
                    "norm_type": "layer_norm",
                    "attention_bias": True,
                },
                "text_config": {
                    "model_type": "qwen3",
                    "vocab_size": 64,
                    "max_position_embeddings": 128,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "num_hidden_layers": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-6,
                    "hidden_act": "silu",
                    "head_dim": 8,
                    "rope_theta": 1000000.0,
                },
            }
        )
        expected_mapping = {
            r"^model\.": "language_model.model.",
            r"^lm_head\.": "language_model.lm_head.",
        }
        assert internvl_cfg.text_config.hf_key_mapping == expected_mapping
        internvl_tower = internvl_cfg.text_config.build()
        internvl_keys = {
            k for spec in internvl_tower.checkpoint_io.load_spec_mapping.values() for k in spec.global_hf_keys
        }
        assert "language_model.model.layers.0.mlp.gate_proj.weight" in internvl_keys
        assert "language_model.model.norm.weight" in internvl_keys
        assert "language_model.lm_head.weight" in internvl_keys
        assert not any(k.startswith("model.language_model.") for k in internvl_keys)
