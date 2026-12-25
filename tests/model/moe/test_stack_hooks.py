"""StackHooks 主干集成、Stage 1 过渡适配、checkpoint 助手与存量模型零改动兼容测试索引。

TestStackHooksContract:
  - test_default_stack_hooks_are_passthrough: 默认 StackHooks 全部钩子保持恒等直通且 build_layer_ctx 为 None
  - test_layer_schedule_identity_and_chinese_docstring: layer_schedule 默认恒等返回注册顺序
  - test_layer_ctx_kwarg_passed_only_when_non_none_single: 单批仅当 build_layer_ctx 非 None 时才传 layer_ctx 关键字
  - test_micro_batch_build_layer_ctx_partial_and_all_none: 微批 build_layer_ctx 部分非 None 传列表、全 None 省略关键字
TestStage1TransitionAndCheckpointHelpers:
  - test_normalize_stage1_layer_output_maps_router_weights_and_extra: 单批字典适配读取 [N,E] router_weights 并保留额外键到 layer_extra
  - test_normalize_stage1_micro_batch_outputs_columnar_and_list: 微批列式字典与 list[LayerForwardOutput] 适配保留全专家 router_weights
  - test_decoder_stack_keep_router_records_full_expert_router_weights: 主干 keep_router 记录的 router_weights 形状为全专家 [N,E] 而非 topk
  - test_unwrap_checkpoint_and_clean_checkpoint_fqn: unwrap_checkpoint 解包单层/嵌套 CheckpointWrapper 且 clean_checkpoint_fqn 清除所有层包装段
TestStackHooksACAndCarry:
  - test_reentrant_ac_namedtuple_carry_grad_and_static_meta_no_replace: 重入 AC 下 NamedTuple Carry 经 layer_ctx/layer_extra 梯度不断裂且 StaticMeta 不触发 dataclasses.replace
  - test_after_stack_runs_before_norm_and_mtp: after_stack 在最终 norm 与 MTPBlock 之前执行
TestStackHooksOffload:
  - test_monotonic_zero_based_offload_block_idx_and_last_consumer_offload: offload_block_idx 稠密 0-based 单调且末消费者 offload 后数值/梯度与无 offload 一致
TestMoEBackboneInputsEmbedsAndDiscovery:
  - test_inputs_embeds_priority_single_and_microbatch_keeps_input_ids: 单批与微批优先消费 inputs_embeds 且保留 input_ids 不被改写
  - test_moe_discovery_bias_recv_hook_freeze_and_grad_scale: 新旧层混合下 iter_moe_blocks/ffns、update_bias、recv hook、freeze 与专家梯度缩放均生效
TestLegacyModelsUntouchedCompatibility:
  - test_glm52_6arg_override_single_and_microbatch_preserve_dsa_and_backward: 未改动 Glm52MoE 6 参覆写在单批/微批下正确传递原始 DSA 字典并前反向绿灯
  - test_glm53_mhc_untouched_single_and_microbatch_forward_backward: 未改动 Glm53TextMoE mHC 展开/折叠覆写在单批/微批下前反向绿灯
  - test_qwen3vl_untouched_deepstack_and_microbatch_forward_backward: 未改动 Qwen3VLTextMoE 原生 _forward DeepStack 与微批路径前反向绿灯
TestMoEFullyShardWithMoEFFN:
  - test_fully_shard_and_backward_with_moeffn_layer: 含 MoEFFN 层的 MoE 模型 fully_shard 分片、前反向与 scale_and_reduce_grad 正常
"""

import dataclasses
import inspect
import unittest
from typing import Any, NamedTuple, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.glm52.dsa_mla import DSAMLAConfig
from xtuner.v1.model.moe.glm52.dsa_topk_sharing import dsa_topk_source_layer
from xtuner.v1.model.moe.glm52.glm52 import Glm52MoE, Glm52MoEConfig
from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoE, Glm53TextMoEConfig
from xtuner.v1.model.moe.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.moe.moe import (
    MoE,
    MoEConfig,
    normalize_stage1_layer_output,
    normalize_stage1_micro_batch_outputs,
)
from xtuner.v1.model.moe.moe import iter_moe_blocks as module_iter_moe_blocks
from xtuner.v1.model.moe.moe import iter_moe_ffns as module_iter_moe_ffns
from xtuner.v1.model.moe.qwen3 import Qwen3MoEConfig
from xtuner.v1.model.moe.qwen3vl_text import Qwen3VLTextMoE
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.model.utils import (
    apply_activation_checkpointing,
    clean_checkpoint_fqn,
    unwrap_checkpoint,
)
from xtuner.v1.model.utils import checkpointing as checkpointing_mod
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer.mhc import MHCConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEBlock
from xtuner.v1.module.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouter, NoAuxRouterConfig, RouterResults
from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch
from xtuner.v1.utils.activation_offload import OffloadManager


class _DummyStream:
    """CPU 环境下替代 torch.cuda.Stream 的外部 CUDA 运行时边界桩。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class _SyncNaiveDispatcher(NaiveDispatcher):
    """以同步参数调用真实 NaiveDispatcher 计算，避免在 CPU 单卡测试触发 CUDA Event/Stream 异步通信边界。"""

    def dispatch_preprocess(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().dispatch_preprocess(**kwargs)

    def dispatch(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().dispatch(**kwargs)

    def dispatch_postprocess(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().dispatch_postprocess(**kwargs)

    def combine_preprocess(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().combine_preprocess(**kwargs)

    def combine(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().combine(**kwargs)

    def combine_postprocess(self, **kwargs: Any) -> Any:
        kwargs["async_op"] = False
        return super().combine_postprocess(**kwargs)


def _apply_cpu_moe_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离 CPU 设备边界并仅在 CUDA 算子内核边界打桩，MoE 主干、decoder layer、gate、MoEBlock 与 NaiveDispatcher 全走真实代码。"""
    # GPU 宿主机上 get_device() 与导入期 DEVICE 常量为 "cuda"，会把 loss 标签/权重、RoPE inv_freq、
    # NoAuxRouter e_score_correction_bias 放到 CUDA；CPU 用例须统一收口到 "cpu"。
    monkeypatch.setattr("xtuner.v1.utils.device._DEVICE", "cpu", raising=False)
    monkeypatch.setattr("xtuner.v1.loss.ce_loss.DEVICE", "cpu")
    monkeypatch.setattr("xtuner.v1.loss.moe_loss.DEVICE", "cpu")
    monkeypatch.setattr("xtuner.v1.loss.mtp_loss.DEVICE", "cpu")
    monkeypatch.setattr("xtuner.v1.model.base.DEVICE", "cpu")
    monkeypatch.setattr("xtuner.v1.model.moe.moe.DEVICE", "cpu")
    monkeypatch.setattr("xtuner.v1.module.rope.rope.DEVICE", "cpu")
    orig_histc = torch.histc

    def _group_gemm_torch(x: torch.Tensor, weight: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
        outs = []
        offset = 0
        for i, count in enumerate(split_sizes.to(torch.long).tolist()):
            if count > 0:
                outs.append(torch.nn.functional.linear(x[offset : offset + count], weight[i]))
            offset += count
        return torch.cat(outs, dim=0) if outs else x.new_empty((0, weight.shape[1]))

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu" and not input.is_floating_point():
            return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr("torch.cuda.Stream", _DummyStream)
    monkeypatch.setattr("xtuner.v1.module.dispatcher.base.permute", cuda_token_permute_torch)
    monkeypatch.setattr("xtuner.v1.module.dispatcher.base.unpermute", cuda_token_unpermute_torch)
    monkeypatch.setattr("xtuner.v1.module.grouped_linear.moe_group_linear.group_gemm", _group_gemm_torch)
    monkeypatch.setattr(torch, "histc", _histc_cpu)


def _use_sync_naive_dispatchers(model: MoE) -> None:
    for layer in model.layers.values():
        if isinstance(getattr(layer, "dispatcher", None), NaiveDispatcher):
            setattr(layer, "dispatcher", _SyncNaiveDispatcher(n_routed_experts=model.config.n_routed_experts))


def _cpu_seq_ctx(ids: torch.Tensor) -> SequenceContext:
    return SequenceContext.from_input_ids((cast("torch.LongTensor", ids),), device="cpu")


def _tiny_moe_config(**overrides: Any) -> MoEConfig:
    base: dict[str, Any] = {
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "num_hidden_layers": 3,
        "hidden_size": 32,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention": MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"),
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "first_k_dense_replace": 1,
        "router": GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
        "balancing_loss_cfg": None,
        "compile_cfg": False,
        "mtp_config": None,
    }
    base.update(overrides)
    return MoEConfig(**base)


def _build_tiny_moe(device: str | torch.device = "cpu", **overrides: Any) -> MoE:
    cfg = _tiny_moe_config(**overrides)
    model = MoE(cfg).to(device=device, dtype=torch.bfloat16)
    model.init_weights()
    model.to(device=device, dtype=torch.bfloat16)
    for module in model.modules():
        if isinstance(module, NoAuxRouter):
            module.e_score_correction_bias.zero_()
    return model


def _tiny_qwen3vl_cfg() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=1,
        num_hidden_layers=3,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        first_k_dense_replace=1,
        router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        compile_cfg=False,
        mtp_config=None,
    )


def _tiny_glm52_cfg() -> Glm52MoEConfig:
    return Glm52MoEConfig(
        vocab_size=64,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1, 2],
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        attention=DSAMLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            index_topk=4,
            index_head_dim=16,
            index_n_heads=2,
            indexer_types=["full", "shared", "shared", "full"],
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        hf_head_dim=4,
        qk_head_dim=8,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        router=NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            router_scaling_factor=2.5,
        ),
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        num_nextn_predict_layers=1,
        mtp_config=None,
        compile_cfg=False,
    )


def _tiny_glm53_cfg() -> Glm53TextMoEConfig:
    return Glm53TextMoEConfig(
        compile_cfg=False,
        vocab_size=64,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1],
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_act_fn_cfg=MoEActFnConfig(act_type="swiglu"),
        swiglu_limit=10.0,
        attention=NoPEDSAMLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_rope_head_dim=0,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_topk=4,
            index_head_dim=8,
            index_n_heads=2,
            index_kpool=2,
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        router=NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
        ),
        mtp_config=None,
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
        glm53_layer_types=["deepseek_sparse_attention"] * 4,  # type: ignore[arg-type]
    )


def _stack_kwargs(model: MoE, seq_ctx: SequenceContext, hidden: torch.Tensor) -> dict[str, Any]:
    pos = model.rotary_emb(hidden, seq_ctx.position_ids)
    return {
        "position_embeddings": pos,
        "seq_ctx": seq_ctx,
        "output": {},
        "keep_router": False,
        "balancing_ctx": None,
        "z_ctx": None,
        "nonpad_indices": torch.nonzero(seq_ctx.mask, as_tuple=True)[1],
        "non_pad_token": int(seq_ctx.mask.sum().item()),
        "num_tokens_global": None,
        "z_world_size": 1,
    }


class TestStackHooksContract:
    """StackHooks 默认行为与 build_layer_ctx 单入参契约。"""

    def test_default_stack_hooks_are_passthrough(self):
        # 验证默认 StackHooks 各钩子返回恒等直通值、build_layer_ctx 为 None、after_layer 接受 LayerForwardOutput
        hooks: StackHooks[Any, Any] = StackHooks()
        h = torch.randn(2, 3, 4)
        seq_ctx = _cpu_seq_ctx(torch.ones(1, 3, dtype=torch.long))
        h_out, meta, carry = hooks.before_stack(h, seq_ctx)
        assert h_out is h and meta is None and carry is None
        assert hooks.build_layer_ctx(0, meta, carry) is None
        assert hooks.offload_tensors_for_layer(0, h, carry) == []
        out2, c2 = hooks.after_layer(0, h, LayerForwardOutput(h), meta, carry)
        assert out2 is h and c2 is carry
        assert hooks.after_stack(h, meta, c2) is h

    def test_layer_schedule_identity_and_chinese_docstring(self):
        # 验证 layer_schedule 默认返回同一 Sequence 对象（零开销恒等）且说明预留用途
        hooks: StackHooks[Any, Any] = StackHooks()
        keys = ["0", "1", "2"]
        assert hooks.layer_schedule(keys) is keys
        assert StackHooks.layer_schedule.__doc__

    def test_layer_ctx_kwarg_passed_only_when_non_none_single(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单批 build_layer_ctx 返回非 None 时传 layer_ctx=，返回 None 时层完全收不到 layer_ctx 关键字
        _apply_cpu_moe_shims(monkeypatch)
        model = _build_tiny_moe(num_hidden_layers=2, first_k_dense_replace=2)
        token = torch.randn(1, 4, 32)

        class _ToggleHooks(StackHooks[None, None]):
            def __init__(self, enabled: bool) -> None:
                self.enabled = enabled

            def build_layer_ctx(self, layer_idx: int, static_meta: None, carry: None) -> Any:
                return token if self.enabled else None

        class _CaptureLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.received: Any = "MISSING"

            def forward(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: Any,
                position_embeddings: Any,
                layer_ctx: Any = "MISSING",
            ) -> LayerForwardOutput:
                self.received = layer_ctx
                return LayerForwardOutput(hidden_states=hidden_states * 1.0)

        l0, l1 = _CaptureLayer(), _CaptureLayer()
        model.layers = nn.ModuleDict({"0": l0, "1": l1})
        h = torch.randn(1, 4, 32)
        sctx = _cpu_seq_ctx(torch.ones(1, 4, dtype=torch.long))

        model.stack_hooks = _ToggleHooks(True)
        model._decoder_stack(hidden_states=h, **_stack_kwargs(model, sctx, h))
        assert l0.received is token and l1.received is token

        l0.received = l1.received = "MISSING"
        model.stack_hooks = _ToggleHooks(False)
        model._decoder_stack(hidden_states=h, **_stack_kwargs(model, sctx, h))
        assert l0.received == "MISSING" and l1.received == "MISSING"

    def test_micro_batch_build_layer_ctx_partial_and_all_none(self, monkeypatch: pytest.MonkeyPatch):
        # 验证微批 build_layer_ctx 部分微批非 None 时层收到 [None, value] 列表，全 None 时不传 layer_ctx 关键字
        _apply_cpu_moe_shims(monkeypatch)
        model = _build_tiny_moe(num_hidden_layers=2, first_k_dense_replace=2)
        value = torch.randn(2)

        class _AsymCtxHooks(StackHooks[str, None]):
            def __init__(self, value: torch.Tensor, partial: bool) -> None:
                self.value = value
                self.partial = partial
                self.calls = 0

            def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
                tag = f"mb{self.calls}"
                self.calls += 1
                return hidden_states, tag, None

            def build_layer_ctx(self, layer_idx: int, static_meta: str | None, carry: None) -> Any:
                if not self.partial or static_meta == "mb0":
                    return None
                return self.value

        class _CtxCaptureLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.received: Any = "MISSING"

            def forward(
                self,
                hidden_states: list[torch.Tensor],
                *,
                seq_ctx: Any,
                position_embeddings: Any,
                layer_ctx: Any = "MISSING",
            ) -> list[LayerForwardOutput]:
                self.received = layer_ctx
                return [LayerForwardOutput(hidden_states=h * 1.0) for h in hidden_states]

        l0, l1 = _CtxCaptureLayer(), _CtxCaptureLayer()
        model.layers = nn.ModuleDict({"0": l0, "1": l1})
        h0 = torch.randn(1, 4, 32)
        h1 = torch.randn(1, 4, 32)
        sctx = _cpu_seq_ctx(torch.ones(1, 4, dtype=torch.long))
        pos = model.rotary_emb(h0, sctx.position_ids)

        def run_mb() -> None:
            model._micro_batch_decoder_stack(
                hidden_states_list=[h0, h1],
                position_embeddings_list=[pos, pos],
                seq_ctx_list=[sctx, sctx],
                router_logits_list=[{}, {}],
                keep_router=False,
                balancing_ctx=None,
                z_ctx=None,
                nonpad_indices=torch.arange(4),
                non_pad_token=4,
                num_tokens_global=None,
                z_world_size=1,
            )

        model.stack_hooks = _AsymCtxHooks(value, partial=True)
        run_mb()
        for layer in (l0, l1):
            assert isinstance(layer.received, list) and len(layer.received) == 2
            assert layer.received[0] is None and torch.equal(layer.received[1], value)

        l0.received = l1.received = "MISSING"
        model.stack_hooks = _AsymCtxHooks(value, partial=False)
        run_mb()
        assert l0.received == "MISSING" and l1.received == "MISSING"


class TestStage1TransitionAndCheckpointHelpers:
    """Stage 1 字典/LayerForwardOutput 过渡适配与公开 checkpoint 解包助手行为测试。"""

    def test_normalize_stage1_layer_output_maps_router_weights_and_extra(self):
        # 验证单批字典适配读取全专家 router_weights（非 topk 权重）并收拢非保留键到 layer_extra，LayerForwardOutput 原样直通
        h = torch.randn(1, 3, 8)
        logits = torch.randn(3, 6)
        full_w = torch.softmax(logits, dim=-1)
        topk_ids = torch.zeros(3, 2, dtype=torch.long)
        extra_ids = torch.ones(3, 2, dtype=torch.long)
        raw = {
            "hidden_states": h,
            "router_logits": logits,
            "router_weights": full_w,
            "router_topk_ids": topk_ids,
            "dsa_topk_ids": extra_ids,
        }
        out = normalize_stage1_layer_output(raw)
        assert isinstance(out, LayerForwardOutput) and out.hidden_states is h
        assert out.router_results is not None
        assert out.router_results["router_weights"] is full_w and out.router_results["router_weights"].shape == (3, 6)
        assert out.router_results["logits"] is logits and out.router_results["topk_ids"] is topk_ids
        assert isinstance(out.layer_extra, dict) and set(out.layer_extra) == {"dsa_topk_ids"}
        assert out.layer_extra["dsa_topk_ids"] is extra_ids

        assert normalize_stage1_layer_output(out) is out
        dense_out = normalize_stage1_layer_output({"hidden_states": h})
        assert dense_out.hidden_states is h and dense_out.router_results is None and dense_out.layer_extra is None

    def test_normalize_stage1_micro_batch_outputs_columnar_and_list(self):
        # 验证微批列式字典与 list[LayerForwardOutput] 适配均保留全专家 [N,E] router_weights、topk_ids 与逐微批 extra
        hs = [torch.randn(1, 4, 8), torch.randn(1, 4, 8)]
        logits = [torch.randn(4, 5), torch.randn(4, 5)]
        ws = [torch.softmax(logits[0], dim=-1), torch.softmax(logits[1], dim=-1)]
        ids = [torch.zeros(4, 2, dtype=torch.long), torch.ones(4, 2, dtype=torch.long)]
        extras = [torch.randn(2, 2), torch.randn(2, 2)]
        raw = {
            "hidden_states": hs,
            "router_logits": logits,
            "router_weights": ws,
            "router_topk_ids": ids,
            "attn_extra": extras,
            "shared_flag": 7,
        }
        outs = normalize_stage1_micro_batch_outputs(raw)
        assert len(outs) == 2
        for i, o in enumerate(outs):
            assert o.hidden_states is hs[i] and o.router_results is not None
            assert o.router_results["router_weights"] is ws[i]
            assert o.router_results["logits"] is logits[i] and o.router_results["topk_ids"] is ids[i]
            assert isinstance(o.layer_extra, dict) and o.layer_extra["attn_extra"] is extras[i]
            assert o.layer_extra["shared_flag"] == 7

        dense_mb = normalize_stage1_micro_batch_outputs({"hidden_states": hs})
        assert len(dense_mb) == 2 and all(o.router_results is None and o.layer_extra is None for o in dense_mb)
        assert dense_mb[0].hidden_states is hs[0] and dense_mb[1].hidden_states is hs[1]

        list_in = [LayerForwardOutput(hs[0]), LayerForwardOutput(hs[1])]
        list_out = normalize_stage1_micro_batch_outputs(list_in)
        assert list_out is not list_in and all(a is b for a, b in zip(list_out, list_in, strict=True))

    def test_decoder_stack_keep_router_records_full_expert_router_weights(self, monkeypatch: pytest.MonkeyPatch):
        # 验证主干 keep_router=True 时 output["router_weights"] 记录全专家 [N,E] 概率而非 [N,K] topk 权重，且 aux_loss 正常消费
        _apply_cpu_moe_shims(monkeypatch)
        n_exp, topk = 8, 2
        model = _build_tiny_moe(n_routed_experts=n_exp, num_experts_per_tok=topk, return_router_results=True)
        ids = torch.arange(16, dtype=torch.long).view(1, 16)
        sctx = _cpu_seq_ctx(ids)
        h = model.embed_tokens(ids)
        pos = model.rotary_emb(h, sctx.position_ids)
        out: dict[str, Any] = {"router_logits": {}, "router_weights": {}}
        h_out = model._decoder_stack(
            hidden_states=h,
            position_embeddings=pos,
            seq_ctx=sctx,
            output=out,
            keep_router=True,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        assert torch.isfinite(h_out.float()).all()
        assert set(out["router_weights"].keys()) == {"layer1", "layer2"}
        for w in out["router_weights"].values():
            assert w.shape[-1] == n_exp and w.numel() == 16 * n_exp
        for lg in out["router_logits"].values():
            assert lg.shape[-1] == n_exp

    def test_unwrap_checkpoint_and_clean_checkpoint_fqn(self):
        # 验证 unwrap_checkpoint 解包单层与多层嵌套 CheckpointWrapper、未包装原样返回，clean_checkpoint_fqn 清除所有位置的包装段（含相邻双段）
        lin = nn.Linear(4, 4)
        wrapped = apply_activation_checkpointing(lin)
        assert isinstance(wrapped, CheckpointWrapper)
        assert unwrap_checkpoint(wrapped) is lin
        assert unwrap_checkpoint(lin) is lin

        double_wrapped = apply_activation_checkpointing(wrapped)
        assert isinstance(double_wrapped, CheckpointWrapper)
        assert unwrap_checkpoint(double_wrapped) is lin
        assert unwrap_checkpoint(apply_activation_checkpointing(apply_activation_checkpointing(lin))) is lin

        seq = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        seq[0] = apply_activation_checkpointing(seq[0])  # type: ignore[assignment]
        names = {n for n, _ in seq.named_parameters()}
        cleaned = {clean_checkpoint_fqn(n) for n in names}
        assert cleaned == {"0.weight", "0.bias", "1.weight", "1.bias"}
        assert clean_checkpoint_fqn("_checkpoint_wrapped_module.0.weight") == "0.weight"
        assert (
            clean_checkpoint_fqn("model._checkpoint_wrapped_module.layers.0._checkpoint_wrapped_module.bias")
            == "model.layers.0.bias"
        )
        assert clean_checkpoint_fqn("model._checkpoint_wrapped_module") == "model"
        assert clean_checkpoint_fqn("plain.fqn") == "plain.fqn"

        # 回归：相邻双 CheckpointWrapper 段（如双层 AC 或 FSDP+AC 嵌套）不得因 middle-dot 重叠只剥一层
        double_fqn = "layers.0._checkpoint_wrapped_module._checkpoint_wrapped_module.input_layernorm.weight"
        assert clean_checkpoint_fqn(double_fqn) == "layers.0.input_layernorm.weight"
        assert clean_checkpoint_fqn("_checkpoint_wrapped_module._checkpoint_wrapped_module.weight") == "weight"

        # 模拟 CheckpointWrapper 嵌套下 named_parameters 的 FQN 清理后与未整体包装时一致
        nested_seq = apply_activation_checkpointing(apply_activation_checkpointing(seq))
        nested_cleaned = {clean_checkpoint_fqn(n) for n, _ in nested_seq.named_parameters()}
        assert nested_cleaned == cleaned

        assert checkpointing_mod.unwrap_checkpoint is unwrap_checkpoint
        assert checkpointing_mod.clean_checkpoint_fqn is clean_checkpoint_fqn
        for name in ("unwrap_checkpoint", "clean_checkpoint_fqn"):
            assert name in checkpointing_mod.__all__


class _StaticMetaOnly:
    __slots__ = ("tag", "meta_tensor")

    def __init__(self, tag: str, meta_tensor: torch.Tensor) -> None:
        self.tag = tag
        self.meta_tensor = meta_tensor


class _DynamicCarry(NamedTuple):
    t: torch.Tensor


class _CarryTestLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lin = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        position_embeddings: Any,
        layer_ctx: torch.Tensor | None = None,
    ) -> LayerForwardOutput:
        base = self.lin(hidden_states)
        out = base + (layer_ctx * 0.5 if layer_ctx is not None else 0.0)
        return LayerForwardOutput(hidden_states=out, router_results=None, layer_extra=out * 1.2)


class _CarryHooks(StackHooks[_StaticMetaOnly, _DynamicCarry]):
    def __init__(self, init_carry: torch.Tensor, meta_tensor: torch.Tensor) -> None:
        self.init_carry = init_carry
        self.meta_tensor = meta_tensor

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, _StaticMetaOnly("meta", self.meta_tensor), _DynamicCarry(self.init_carry)

    def build_layer_ctx(
        self, layer_idx: int, static_meta: _StaticMetaOnly | None, carry: _DynamicCarry | None
    ) -> torch.Tensor | None:
        assert static_meta is not None and static_meta.tag == "meta"
        return carry.t if carry is not None else None

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: _StaticMetaOnly | None,
        carry: _DynamicCarry | None,
    ) -> tuple[torch.Tensor, _DynamicCarry]:
        assert isinstance(layer_out.layer_extra, torch.Tensor)
        return hidden_states, _DynamicCarry(layer_out.layer_extra)


class TestStackHooksACAndCarry:
    """StackHooks 与重入 AC / MTP 顺序交互测试。"""

    def test_reentrant_ac_namedtuple_carry_grad_and_static_meta_no_replace(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 DynamicCarry(NamedTuple) 经 layer_ctx/layer_extra 跨重入 AC 层梯度与非 checkpoint 参考一致，StaticMeta 不触发 dataclasses.replace
        _apply_cpu_moe_shims(monkeypatch)
        torch.manual_seed(123)
        model = _build_tiny_moe(num_hidden_layers=3, first_k_dense_replace=3)
        model.config.first_k_dense_replace = 3

        layer_sds = []
        for _ in range(3):
            layer = _CarryTestLayer(32).to(device="cpu", dtype=torch.bfloat16)
            nn.init.normal_(layer.lin.weight, std=0.05)
            layer_sds.append({k: v.detach().clone() for k, v in layer.state_dict().items()})

        meta_tensor = torch.randn(32, dtype=torch.bfloat16)
        meta_obj = _StaticMetaOnly("m", meta_tensor)
        meta_leaves, _ = tree_flatten(meta_obj)
        assert len(meta_leaves) == 1 and meta_leaves[0] is meta_obj
        assert not dataclasses.is_dataclass(_StaticMetaOnly) and hasattr(_StaticMetaOnly, "__slots__")

        seq_ctx = _cpu_seq_ctx(torch.arange(1, 9).view(1, 8))

        def run_stack():
            emb = model.embed_tokens(seq_ctx.input_ids).detach()
            pos = model.rotary_emb(model.embed_tokens(seq_ctx.input_ids), seq_ctx.position_ids)
            return model._decoder_stack(
                hidden_states=emb,
                position_embeddings=pos,
                seq_ctx=seq_ctx,
                output={},
                keep_router=False,
                balancing_ctx=None,
                z_ctx=None,
                nonpad_indices=torch.arange(8),
                non_pad_token=8,
                num_tokens_global=None,
                z_world_size=1,
            )

        # 1) 重入 AC 路径
        ac_layers = []
        for i in range(3):
            layer = _CarryTestLayer(32).to(device="cpu", dtype=torch.bfloat16)
            layer.load_state_dict(layer_sds[i])
            ac_layers.append(apply_activation_checkpointing(layer, preserve_rng_state=True))
        model.layers = nn.ModuleDict({str(i): ac_layers[i] for i in range(3)})
        init_carry_ac = torch.randn(1, 8, 32, dtype=torch.bfloat16, requires_grad=True)
        carry_leaves, _ = tree_flatten(_DynamicCarry(init_carry_ac))
        assert carry_leaves == [init_carry_ac]
        model.stack_hooks = _CarryHooks(init_carry_ac, meta_tensor)

        orig_replace = dataclasses.replace

        def spy_replace(obj: Any, *args: Any, **kwargs: Any) -> Any:
            assert not isinstance(obj, _StaticMetaOnly), "StaticMeta must never go through dataclasses.replace"
            return orig_replace(obj, *args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("dataclasses.replace", spy_replace)
            h_ac = run_stack()
            h_ac.float().square().mean().backward()
        assert init_carry_ac.grad is not None and init_carry_ac.grad.abs().sum() > 0

        # 2) 非 checkpoint 参考路径（同权重、同输入、同初始 carry）
        eager_layers = []
        for i in range(3):
            layer = _CarryTestLayer(32).to(device="cpu", dtype=torch.bfloat16)
            layer.load_state_dict(layer_sds[i])
            eager_layers.append(layer)
        model.layers = nn.ModuleDict({str(i): eager_layers[i] for i in range(3)})
        model.zero_grad(set_to_none=True)
        init_carry_eager = init_carry_ac.detach().clone().requires_grad_(True)
        model.stack_hooks = _CarryHooks(init_carry_eager, meta_tensor)
        h_eager = run_stack()
        loss_eager = h_eager.float().square().mean()
        loss_eager.backward()

        torch.testing.assert_close(h_ac.detach().float(), h_eager.detach().float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(init_carry_ac.grad, init_carry_eager.grad, atol=2e-3, rtol=2e-3)
        for layer in eager_layers:
            assert layer.lin.weight.grad is not None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_after_stack_runs_before_norm_and_mtp(self):
        # 验证 after_stack 的结果同时作为最终 norm 和 MTPBlock 的输入（在二者之前执行）
        from xtuner.v1.module.mtp import MTPConfig

        cfg = _tiny_moe_config(
            mtp_config=MTPConfig(num_layers=1, share_weights=True),
            router=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
            ),
        )
        model = MoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()
        events: list[str] = []

        class _RecordHooks(StackHooks[None, None]):
            def after_stack(self, hidden_states: torch.Tensor, static_meta: None, carry: None) -> torch.Tensor:
                events.append("after_stack")
                return hidden_states * 3.0

        model.stack_hooks = _RecordHooks()
        orig_norm_fwd = model.norm.forward

        def norm_spy(x: torch.Tensor):
            events.append("norm")
            assert events[0] == "after_stack"
            return orig_norm_fwd(x)

        model.norm.forward = norm_spy  # type: ignore[method-assign]
        data = {
            "seq_ctx": SequenceContext.from_input_ids((torch.randint(0, 64, (1, 8), device="cuda"),), device="cuda"),
            "shifted_labels": torch.randint(0, 64, (1, 8), device="cuda"),
        }
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out = model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx)
        assert out.loss is not None
        assert events[0] == "after_stack" and "norm" in events[1:]
        assert out.mtp_loss is not None


class _OffloadSpyMoE(MoE):
    def __init__(self, config: MoEConfig) -> None:
        super().__init__(config)
        self.offload_windows: list[tuple[int, int]] = []

    def _saved_tensors_offload_ctx(self, block_idx: int, tensors: list[torch.Tensor]):
        self.offload_windows.append((block_idx, len(tensors)))
        return super()._saved_tensors_offload_ctx(block_idx, tensors)


class _DenseLayerCtx(NamedTuple):
    carry_in: torch.Tensor | None
    extra_token: torch.Tensor | None


class _DenseCarryLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lin = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        position_embeddings: Any,
        layer_ctx: _DenseLayerCtx | None = None,
    ) -> LayerForwardOutput:
        carry_in = layer_ctx.carry_in if layer_ctx is not None else None
        extra_token = layer_ctx.extra_token if layer_ctx is not None else None
        x = hidden_states * (carry_in if carry_in is not None else 1.0)
        out = self.lin(x)
        return LayerForwardOutput(hidden_states=out, layer_extra=extra_token)


class _LastConsumerOffloadHooks(StackHooks[None, torch.Tensor]):
    """Carry is consumed by layers 0..2 (last consumer = 2); extra buffer offloaded at layer 3 creates a following window."""

    def __init__(self, carry: torch.Tensor, extra3: torch.Tensor, enabled: bool = True) -> None:
        self.carry = carry
        self.extra3 = extra3
        self.enabled = enabled

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, None, self.carry

    def build_layer_ctx(self, layer_idx: int, static_meta: None, carry: torch.Tensor | None) -> _DenseLayerCtx:
        return _DenseLayerCtx(
            carry_in=carry if layer_idx < 3 else None,
            extra_token=self.extra3 if layer_idx == 3 else None,
        )

    def offload_tensors_for_layer(self, layer_idx: int, hidden_states: torch.Tensor, carry: torch.Tensor | None):
        # 末消费者（layer 2）才返回跨层 carry；layer 3 返回一个当前层内的额外张量形成下一 offload 窗口
        if not self.enabled:
            return []
        if layer_idx == 2 and carry is not None:
            return [carry]
        if layer_idx == 3:
            return [self.extra3]
        return []

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: None,
        carry: torch.Tensor | None,
    ):
        return hidden_states, carry


class TestStackHooksOffload:
    """StackHooks offload 序号与末消费者契约的真实 D2H/H2D 测试。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_monotonic_zero_based_offload_block_idx_and_last_consumer_offload(self, monkeypatch: pytest.MonkeyPatch):
        # 验证仅层 2/3 开启 offload 时窗口 block_idx 为稠密 [0, 1] 而非物理 [2, 3]，且末消费者 carry 在后续窗口 resize_(0) 后前反向仍与无 offload 一致
        cfg = _tiny_moe_config(num_hidden_layers=4, first_k_dense_replace=4)
        model = _OffloadSpyMoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()
        model.layers = nn.ModuleDict({str(i): _DenseCarryLayer(32).cuda().to(torch.bfloat16) for i in range(4)})
        model.config.first_k_dense_replace = 4

        input_ids = cast("torch.LongTensor", torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device="cuda"))
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        pos = model.rotary_emb(model.embed_tokens(seq_ctx.input_ids), seq_ctx.position_ids)

        def run_stack(offload: bool, carry_leaf: torch.Tensor):
            model.zero_grad(set_to_none=True)
            extra3 = torch.ones(1, 8, 32, device="cuda", dtype=torch.bfloat16)
            model.stack_hooks = _LastConsumerOffloadHooks(carry_leaf, extra3, enabled=offload)
            model.offload_windows.clear()
            with monkeypatch.context() as m:
                m.setenv("XTUNER_ACTIVATION_OFFLOAD", "1" if offload else "0")
                OffloadManager().clear(clear_pin_memory_cache=True)
                try:
                    h = model._decoder_stack(
                        hidden_states=torch.ones(1, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True),
                        position_embeddings=pos,
                        seq_ctx=seq_ctx,
                        output={},
                        keep_router=False,
                        balancing_ctx=None,
                        z_ctx=None,
                        nonpad_indices=torch.arange(8, device="cuda"),
                        non_pad_token=8,
                        num_tokens_global=None,
                        z_world_size=1,
                    )
                    loss = h.float().square().mean()
                    loss.backward()
                    torch.cuda.synchronize()
                    had_offload_items = len(OffloadManager().pin_memory_cache) > 0 if offload else False
                    windows = list(model.offload_windows)
                finally:
                    OffloadManager().clear(clear_pin_memory_cache=True)
            assert carry_leaf.grad is not None
            return loss.detach(), carry_leaf.grad.detach().clone(), windows, had_offload_items

        carry0 = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        carry1 = carry0.detach().clone().requires_grad_(True)
        loss_off, g_off, windows, had_items = run_stack(True, carry0)
        loss_no, g_no, windows_no, _ = run_stack(False, carry1)

        # 非空窗口只在 layer 2 与 layer 3 触发，block_idx 必须严格为 0 和 1（不是物理 layer_idx 2 和 3）
        non_empty_blocks = [b for b, n in windows if n > 0]
        assert non_empty_blocks == [0, 1], f"expected dense 0-based offload blocks [0, 1], got {non_empty_blocks}"
        non_empty_blocks_no = [b for b, n in windows_no if n > 0]
        assert non_empty_blocks_no == [], f"expected no offload windows when env off, got {non_empty_blocks_no}"
        assert had_items, "expected real offload manager to allocate pinned buffers"

        torch.testing.assert_close(loss_off, loss_no, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_off, g_no, atol=2e-3, rtol=2e-3)


class _MoEFFNWrapperLayer(nn.Module):
    """Minimal custom frontier-style layer hosting ``self.mlp = MoEFFN(...)``."""

    def __init__(self, mlp: MoEFFN, hidden_size: int) -> None:
        super().__init__()
        self.mlp = mlp
        self.norm = RMSNorm(hidden_size)

    def _before_mlp(self, h: torch.Tensor, *, seq_ctx: SequenceContext, **_kwargs: Any) -> PreMLPStep[torch.Tensor]:
        return PreMLPStep(self.norm(h), h)

    def _after_mlp(self, out: torch.Tensor, rr: RouterResults, step: PreMLPStep[torch.Tensor]) -> LayerForwardOutput:
        return LayerForwardOutput(hidden_states=step.state + out, router_results=rr)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: Any,
        layer_ctx: Any = None,
    ) -> Any:
        if isinstance(hidden_states, list):
            assert isinstance(seq_ctx, list)
            pos_list = (
                position_embeddings
                if isinstance(position_embeddings, list)
                else [position_embeddings] * len(hidden_states)
            )
            return forward_domino_moe_layer(
                self.mlp,
                hidden_states,
                seq_ctx_list=seq_ctx,
                position_embeddings_list=pos_list,
                before_mlp=self._before_mlp,
                after_mlp=self._after_mlp,
                layer_ctx_list=layer_ctx,
            )
        assert isinstance(seq_ctx, SequenceContext)
        step = self._before_mlp(hidden_states, seq_ctx=seq_ctx)
        out, rr = self.mlp(step.ffn_input, seq_ctx)
        return self._after_mlp(out, rr, step)


class TestMoEBackboneInputsEmbedsAndDiscovery:
    """MoE 主干 inputs_embeds 优先级与新旧 MoE 组件发现测试。"""

    def test_inputs_embeds_priority_single_and_microbatch_keeps_input_ids(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 input_ids 与 inputs_embeds 同时存在时优先用 inputs_embeds，且 seq_ctx.input_ids 内容与对象不变
        _apply_cpu_moe_shims(monkeypatch)
        model = _build_tiny_moe(num_hidden_layers=2, first_k_dense_replace=1)
        torch.manual_seed(5)
        ids = torch.randint(0, 64, (1, 8))
        seq = _cpu_seq_ctx(ids)
        orig_ids = seq.input_ids
        emb = torch.randn(1, 8, 32, dtype=torch.bfloat16) * 3.0
        seq_both = seq.copy(inputs_embeds=emb)
        seq_only_emb = seq.copy(input_ids=None, inputs_embeds=emb)
        seq_only_ids = seq.copy(inputs_embeds=None)

        data: Any = {"seq_ctx": seq_both, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out_both = model(seq_ctx=seq_both, loss_ctx=loss_ctx)
        out_only_emb = model(seq_ctx=seq_only_emb, loss_ctx=loss_ctx)
        out_only_ids = model(seq_ctx=seq_only_ids, loss_ctx=loss_ctx)
        logits_both, logits_emb, logits_ids = out_both.logits, out_only_emb.logits, out_only_ids.logits
        assert logits_both is not None and logits_emb is not None and logits_ids is not None
        torch.testing.assert_close(logits_both.float(), logits_emb.float(), atol=1e-5, rtol=1e-5)
        assert not torch.allclose(logits_both.float(), logits_ids.float(), atol=1e-2)
        assert seq_both.input_ids is orig_ids and seq_both.input_ids is not None
        assert torch.equal(seq_both.input_ids, ids)

        # 微批路径同样优先 inputs_embeds（换成支持微批 list 且不依赖异步通信的探针层）
        class _MBProbeLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.5, dtype=torch.bfloat16))

            def forward(self, hidden_states: Any, *, seq_ctx: Any, position_embeddings: Any) -> dict[str, Any]:
                assert isinstance(hidden_states, list)
                outs = [h * self.scale for h in hidden_states]
                bsz, slen = outs[0].shape[:2]
                n = bsz * slen
                e = 4
                # 列式字典返回以同时覆盖 legacy columnar dict 适配路径
                return {
                    "hidden_states": outs,
                    "router_logits": [torch.ones(n, e, dtype=torch.float32) for _ in outs],
                    "router_weights": [torch.full((n, e), 0.25, dtype=torch.float32) for _ in outs],
                    "router_topk_ids": [torch.zeros(n, 2, dtype=torch.long) for _ in outs],
                }

        model.layers = nn.ModuleDict(
            {
                "0": _MBProbeLayer().to(device="cpu", dtype=torch.bfloat16),
                "1": _MBProbeLayer().to(device="cpu", dtype=torch.bfloat16),
            }
        )
        model.config.first_k_dense_replace = 0

        seqs_both = [seq_both.copy(), seq_both.copy()]
        seqs_emb = [seq_only_emb.copy(), seq_only_emb.copy()]
        batch_both: list[Any] = [{"seq_ctx": s, "shifted_labels": ids.clone()} for s in seqs_both]
        batch_emb: list[Any] = [{"seq_ctx": s, "shifted_labels": ids.clone()} for s in seqs_emb]
        lc_both = model.build_loss_ctx_batch(batch_both, sp_mesh=None)
        lc_emb = model.build_loss_ctx_batch(batch_emb, sp_mesh=None)
        m_out_both = model(seq_ctx=seqs_both, loss_ctx=lc_both)
        m_out_emb = model(seq_ctx=seqs_emb, loss_ctx=lc_emb)
        assert m_out_both.loss is not None and m_out_emb.loss is not None
        torch.testing.assert_close(m_out_both.loss.float(), m_out_emb.loss.float(), atol=1e-4, rtol=1e-4)
        for s in seqs_both:
            assert s.input_ids is not None
            assert torch.equal(s.input_ids, ids)

    def test_moe_discovery_bias_recv_hook_freeze_and_grad_scale(self, monkeypatch: pytest.MonkeyPatch):
        # 验证同一 MoE 模型内混合 MoEDecoderLayer 与 MoEFFN(layer.mlp) 时各类组件发现与更新接口全部生效
        _apply_cpu_moe_shims(monkeypatch)
        cfg = _tiny_moe_config(
            num_hidden_layers=3,
            first_k_dense_replace=0,
            router=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
                router_bias_update_speed=0.5,
            ),
        )
        model: Any = MoE(cfg).to(device="cpu", dtype=torch.bfloat16)
        model.init_weights()
        model.to(device="cpu", dtype=torch.bfloat16)
        torch.manual_seed(99)
        mlp_layer = _MoEFFNWrapperLayer(
            MoEFFN(
                MoEFFNConfig(
                    hidden_size=32,
                    moe_intermediate_size=32,
                    n_routed_experts=4,
                    num_experts_per_tok=2,
                    n_shared_experts=1,
                    router_config=cfg.router,
                ),
                layer_idx=2,
            ),
            32,
        ).to(device="cpu", dtype=torch.bfloat16)
        for p in mlp_layer.parameters():
            torch.nn.init.normal_(p, std=0.02)
        cast(NoAuxRouter, mlp_layer.mlp.gate.router).e_score_correction_bias.zero_()
        model.layers["2"] = mlp_layer

        blocks = dict(model.iter_moe_blocks())
        assert "layers.0.experts" in blocks and "layers.2.mlp.experts" in blocks
        assert all(isinstance(b, MoEBlock) for b in blocks.values())
        assert set(dict(module_iter_moe_blocks(model)).keys()) == set(blocks.keys())
        ffns = dict(model.iter_moe_ffns())
        assert set(dict(module_iter_moe_ffns(model)).keys()) == set(ffns.keys())
        assert list(ffns.keys()) == ["layers.2.mlp"]

        hook = lambda n: None  # noqa: E731
        l0_any: Any = model.layers["0"]
        l2_mlp_any: Any = model.layers["2"].mlp
        model._set_recv_tokens_hook(hook)
        assert l0_any.recv_tokens_hook is hook
        assert l2_mlp_any.recv_tokens_hook is hook
        model._set_recv_tokens_hook(None)
        assert l0_any.recv_tokens_hook is None and l2_mlp_any.recv_tokens_hook is None

        model.freeze_routers(True)
        assert not model.layers["0"].gate.weight.requires_grad
        assert not model.layers["2"].mlp.gate.weight.requires_grad
        model.freeze_routers(False)
        assert model.layers["0"].gate.weight.requires_grad
        assert model.layers["2"].mlp.gate.weight.requires_grad
        model.config.freeze_routers = False

        # update_bias 同时更新 legacy layer.gate 和 MoEFFN mlp.gate 的 e_score_correction_bias
        with torch.no_grad():
            model.layers["0"].gate.router.e_score_correction_bias.zero_()
            model.layers["2"].mlp.gate.router.e_score_correction_bias.zero_()
        legacy_bias_before = model.layers["0"].gate.router.e_score_correction_bias.detach().clone()
        ffn_bias_before = model.layers["2"].mlp.gate.router.e_score_correction_bias.detach().clone()
        counts = torch.zeros((3, 4), dtype=torch.float32)
        expected = torch.full((3, 4), 1.0, dtype=torch.float32)
        counts[:, 0] = 10.0  # expert 0 overloaded everywhere -> bias decreases
        model.update_bias(counts, expected)
        legacy_bias_after = model.layers["0"].gate.router.e_score_correction_bias.detach()
        ffn_bias_after = model.layers["2"].mlp.gate.router.e_score_correction_bias.detach()
        assert float(legacy_bias_after[0] - legacy_bias_before[0]) < 0
        assert float(ffn_bias_after[0] - ffn_bias_before[0]) < 0
        assert torch.isfinite(ffn_bias_after).all()

        # scale_and_reduce_grad 按 MoEBlock 参数身份缩放专家梯度（含 mlp.experts），不缩放 gate
        model.config.expert_tp_size = (
            2  # 令 expert_parallel_size = 2（无 FSDP 时 reduce_replicated_grads 对普通 Tensor 为本地跳过）
        )
        for p in model.parameters():
            p.grad = torch.ones_like(p) if p.is_floating_point() else None
        model.scale_and_reduce_grad()
        assert torch.allclose(
            model.layers["0"].experts.fused_w2.weight.grad,
            torch.full_like(model.layers["0"].experts.fused_w2.weight, 0.5),
        )
        assert torch.allclose(
            model.layers["2"].mlp.experts.fused_w2.weight.grad,
            torch.full_like(model.layers["2"].mlp.experts.fused_w2.weight, 0.5),
        )
        assert torch.allclose(
            model.layers["2"].mlp.gate.weight.grad, torch.ones_like(model.layers["2"].mlp.gate.weight)
        )
        model.config.expert_tp_size = 1

        # 正向跑通含 MoEFFN 层的完整主干前向（legacy 与 MoEFFN 并存于同一栈循环）
        seq_ctx = _cpu_seq_ctx(torch.randint(0, 64, (1, 8)))
        data = {"seq_ctx": seq_ctx, "shifted_labels": torch.randint(0, 64, (1, 8))}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out.loss is not None
        out.loss.backward()
        assert torch.isfinite(out.loss)


class TestLegacyModelsUntouchedCompatibility:
    """未迁移到 StackHooks 的存量模型（Glm52MoE / Glm53TextMoE / Qwen3VLTextMoE）在新 MoE 主干上的零改动兼容。"""

    def _run_single_and_micro_backward(self, model: MoE, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = _cpu_seq_ctx(ids)
        ids_b = ids.flip(-1)
        s1 = _cpu_seq_ctx(ids_b)
        batch: list[Any] = [
            {"seq_ctx": s0, "shifted_labels": ids.clone()},
            {"seq_ctx": s1, "shifted_labels": ids_b.clone()},
        ]
        lcs = model.build_loss_ctx_batch(batch, sp_mesh=None)

        model.zero_grad(set_to_none=True)
        out_s = model(seq_ctx=s0, loss_ctx=lcs[0])
        assert out_s.loss is not None and out_s.loss.device.type == "cpu" and torch.isfinite(out_s.loss)
        out_s.loss.backward()
        grads_s = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads_s and all(g.device.type == "cpu" for g in grads_s) and any(g.abs().sum() > 0 for g in grads_s)

        model.zero_grad(set_to_none=True)
        out_m = model(seq_ctx=[s0, s1], loss_ctx=lcs)
        assert out_m.loss is not None and out_m.loss.device.type == "cpu" and torch.isfinite(out_m.loss)
        out_m.loss.backward()
        grads_m = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads_m and any(g.abs().sum() > 0 for g in grads_m)
        return out_s.loss.detach(), out_m.loss.detach()

    def test_glm52_6arg_override_single_and_microbatch_preserve_dsa_and_backward(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # 验证未改动的 Glm52MoE._call_decoder_layer 原 6 参覆写拿到原始 previous_layer_results 字典（含 dsa_topk_ids），单批/微批前反向绿灯
        _apply_cpu_moe_shims(monkeypatch)
        assert "_call_decoder_layer" in Glm52MoE.__dict__
        torch.manual_seed(31)
        cfg = _tiny_glm52_cfg()
        model = Glm52MoE(cfg).to(device="cpu", dtype=torch.bfloat16)
        model.init_weights()
        model.to(device="cpu", dtype=torch.bfloat16)
        _use_sync_naive_dispatchers(model)
        assert type(model)._call_decoder_layer is not MoE._call_decoder_layer
        assert set(inspect.signature(model._call_decoder_layer).parameters) == {
            "decoder_layer",
            "layer_idx",
            "hidden_states",
            "position_embeddings",
            "seq_ctx",
            "previous_layer_results",
        }

        ids = torch.randint(0, 64, (1, 16))
        sctx = _cpu_seq_ctx(ids)
        self._run_single_and_micro_backward(model, ids)

        # 手动显式传递 dsa_topk_ids 逐层参考：若主干未透传原始字典 previous_layer_results 则 DSA 跨层索引必不一致
        def manual_single(h: torch.Tensor, s: SequenceContext) -> torch.Tensor:
            pos = model.rotary_emb(h, s.position_ids)
            dsa_ids = None
            for idx_str, layer in model.layers.items():
                lidx = int(idx_str)
                src = dsa_topk_source_layer(
                    layer_idx=lidx,
                    indexer_types=cfg.attention.indexer_types,
                    index_skip_topk_offset=cfg.attention.index_skip_topk_offset,
                    index_topk_freq=cfg.attention.index_topk_freq,
                )
                feed_ids = None if src == lidx else dsa_ids
                res = layer(h, position_embeddings=pos, seq_ctx=s, dsa_topk_ids=feed_ids)
                h = res["hidden_states"]
                dsa_ids = res["dsa_topk_ids"]
            return h

        emb = model.embed_tokens(ids).detach()
        h_stack = model._decoder_stack(hidden_states=emb, **_stack_kwargs(model, sctx, emb))
        h_manual = manual_single(emb.clone(), sctx)
        torch.testing.assert_close(h_stack.float(), h_manual.float(), atol=1e-4, rtol=1e-4)

        # 主干 output["router_weights"] 必须记录 [N, E=8] 全专家权重而非 [N, K=2] topk 权重
        router_out: dict[str, Any] = {"router_logits": {}, "router_weights": {}}
        kw = _stack_kwargs(model, sctx, emb)
        kw["output"] = router_out
        kw["keep_router"] = True
        model._decoder_stack(hidden_states=emb, **kw)
        assert router_out["router_weights"]["layer1"].shape[-1] == cfg.n_routed_experts
        assert router_out["router_weights"]["layer1"].numel() == 16 * cfg.n_routed_experts

    def test_glm53_mhc_untouched_single_and_microbatch_forward_backward(self, monkeypatch: pytest.MonkeyPatch):
        # 验证未改动的 Glm53TextMoE._decoder_stack / _micro_batch_decoder_stack mHC 覆写在新主干上正常展开折叠且前反向绿灯
        _apply_cpu_moe_shims(monkeypatch)
        assert "_decoder_stack" in Glm53TextMoE.__dict__
        assert "_micro_batch_decoder_stack" in Glm53TextMoE.__dict__
        torch.manual_seed(55)
        cfg = _tiny_glm53_cfg()
        model = Glm53TextMoE(cfg).to(device="cpu", dtype=torch.bfloat16)
        model.init_weights()
        model.to(device="cpu", dtype=torch.bfloat16)
        _use_sync_naive_dispatchers(model)

        ids = torch.randint(0, 64, (1, 16))
        sctx = _cpu_seq_ctx(ids)
        emb = model.embed_tokens(ids)
        streams = model._expand_hc(emb)
        assert streams.shape == (1, 16, cfg.mhc.hc_mult, cfg.hidden_size)
        assert torch.equal(model._collapse_hc(streams), streams.mean(dim=-2))

        self._run_single_and_micro_backward(model, ids)
        h_stack = model._decoder_stack(hidden_states=emb, **_stack_kwargs(model, sctx, emb))
        assert h_stack.shape == (1, 16, cfg.hidden_size) and torch.isfinite(h_stack.float()).all()

    def test_qwen3vl_untouched_deepstack_and_microbatch_forward_backward(self, monkeypatch: pytest.MonkeyPatch):
        # 验证未改动的 Qwen3VLTextMoE 原生 _forward DeepStack 注入与无 DeepStack 回退、微批默认路径前反向均绿灯
        _apply_cpu_moe_shims(monkeypatch)
        assert "_forward" in Qwen3VLTextMoE.__dict__
        torch.manual_seed(7)
        cfg = _tiny_qwen3vl_cfg()
        model = Qwen3VLTextMoE(cfg).to(device="cpu", dtype=torch.bfloat16)
        model.init_weights()
        model.to(device="cpu", dtype=torch.bfloat16)
        _use_sync_naive_dispatchers(model)

        ids = torch.randint(0, 64, (1, 12))
        s0 = _cpu_seq_ctx(ids)
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[0, [2, 5, 7]] = True
        visual_embeds = [torch.randn(3, 32, dtype=torch.bfloat16) * 0.5 for _ in range(2)]
        seq_ds = s0.copy(deepstack_visual_embeds=visual_embeds, visual_pos_masks=mask)
        lc_ds = model.build_loss_ctx_batch([{"seq_ctx": seq_ds, "shifted_labels": ids.clone()}], sp_mesh=None)[0]

        model.zero_grad(set_to_none=True)
        out_ds = model(seq_ctx=seq_ds, loss_ctx=lc_ds)
        assert out_ds.loss is not None and torch.isfinite(out_ds.loss)
        out_ds.loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

        # 手动逐层参考验证旧顶层 deepstack_visual_embeds 仍按原生 _forward 语义注入
        h = model.embed_tokens(ids)
        pos = model.rotary_emb(h, seq_ds.position_ids)
        for idx_str, layer in model.layers.items():
            lidx = int(idx_str)
            h = layer(h, position_embeddings=pos, seq_ctx=seq_ds)["hidden_states"]
            if lidx < len(visual_embeds):
                local = h[mask, :].clone() + visual_embeds[lidx].to(h.dtype)
                h[mask, :] = local
        h_ref = model.norm(h)
        _, (lm_logits, _) = model.lm_head(h_ref, None)
        ds_logits = out_ds.logits
        assert ds_logits is not None
        torch.testing.assert_close(ds_logits.float(), lm_logits.reshape(ds_logits.shape).float(), atol=0, rtol=0)

        # 无 DeepStack 回退基类 _forward 与微批默认栈循环均正常前反向
        s_plain0 = s0.copy(deepstack_visual_embeds=None, visual_pos_masks=None)
        out_plain = model(seq_ctx=s_plain0, loss_ctx=lc_ds)
        assert out_plain.loss is not None and torch.isfinite(out_plain.loss)
        self._run_single_and_micro_backward(model, ids)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/NCCL")
class TestMoEFullyShardWithMoEFFN(DeterministicDDPTestCase):
    """MoE 包含 MoEFFN(layer.mlp) 层时的 FSDP fully_shard 与梯度归约集成测试。"""

    @property
    def world_size(self) -> int:
        import os

        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_fully_shard_and_backward_with_moeffn_layer(self):
        # 验证挂载 MoEFFN 的层经过 MoE.fully_shard 后正常前反向，专家参数由 MoEBlock 发现且 scale_and_reduce_grad 可执行
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        cfg = _tiny_moe_config(num_hidden_layers=3, first_k_dense_replace=1)
        model = MoE(cfg)
        model.layers["2"] = _MoEFFNWrapperLayer(
            MoEFFN(
                MoEFFNConfig(hidden_size=32, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2),
                layer_idx=1,
            ),
            32,
        )
        model = model.cuda().to(torch.bfloat16)
        model.init_weights()
        model.fully_shard(
            FSDPConfig(
                cpu_offload=False,
                ep_size=1,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                torch_compile=False,
                recompute_ratio=0.0,
            )
        )
        model.train()

        blocks = dict(model.iter_moe_blocks())
        assert "layers.2.mlp.experts" in blocks
        assert "layers.1.experts" in blocks
        # 专家参数已被 FSDP 分片为 DTensor（MoEBlock 内的参数被 FSDP 单元识别分片，非裸 Parameter）
        assert any(isinstance(p, DTensor) for p in blocks["layers.2.mlp.experts"].parameters())

        ids = torch.randint(0, 64, (1, 8), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out.loss is not None
        out.loss.float().backward()
        model.scale_and_reduce_grad()
        assert torch.isfinite(out.loss)
        for _, ffn in model.iter_moe_ffns():
            assert ffn.gate.weight.grad is not None

        dist.barrier()
        dist.destroy_process_group(pg)
