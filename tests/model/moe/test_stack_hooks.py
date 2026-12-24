"""StackHooks 主干集成与 MoE 组件发现公开行为测试索引。

TestStackHooksContract:
  - test_default_stack_hooks_are_passthrough: 默认 StackHooks 全部钩子保持恒等直通
  - test_layer_schedule_identity_and_chinese_docstring: layer_schedule 默认恒等返回注册顺序
  - test_micro_batch_layer_kwargs_union_missing_key_in_first_mb: 微批 0 返回空 layer_kwargs 时按键并集传递微批 1 的键并补 None
TestStackHooksACAndCarry:
  - test_reentrant_ac_namedtuple_carry_grad_and_static_meta_no_replace: 重入 AC 下 NamedTuple DynamicCarry 梯度不断裂且 StaticMeta 非 PyTree 不触发 dataclasses.replace
  - test_after_stack_runs_before_norm_and_mtp: after_stack 在最终 norm 与 MTPBlock 之前执行
TestStackHooksOffload:
  - test_monotonic_zero_based_offload_block_idx_and_last_consumer_offload: offload_block_idx 稠密 0-based 单调且末消费者 offload 后数值/梯度与无 offload 一致
TestMoEBackboneInputsEmbedsAndDiscovery:
  - test_inputs_embeds_priority_single_and_microbatch_keeps_input_ids: 单批与微批优先消费 inputs_embeds 且保留 input_ids 不被改写
  - test_moe_discovery_bias_recv_hook_freeze_and_grad_scale: 新旧层混合下 iter_moe_blocks/ffns、update_bias、recv hook、freeze 与专家梯度缩放均生效
TestMoEFullyShardWithMoEFFN:
  - test_fully_shard_and_backward_with_moeffn_layer: 含 MoEFFN 层的 MoE 模型 fully_shard 分片、前反向与 scale_and_reduce_grad 正常
"""

import dataclasses
import unittest
from typing import Any, NamedTuple, cast
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.moe import MoE, MoEConfig
from xtuner.v1.model.moe.moe import iter_moe_blocks as module_iter_moe_blocks
from xtuner.v1.model.moe.moe import iter_moe_ffns as module_iter_moe_ffns
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.model.utils import apply_activation_checkpointing
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEBlock
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig, PreMoEOutput
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig
from xtuner.v1.utils.activation_offload import OffloadManager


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


def _build_tiny_moe(**overrides: Any) -> MoE:
    cfg = _tiny_moe_config(**overrides)
    model = MoE(cfg)
    model = model.cuda().to(torch.bfloat16)
    model.init_weights()
    return model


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
        carry_t: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        base = self.lin(hidden_states)
        out = base + (carry_t * 0.5 if carry_t is not None else 0.0)
        return {"hidden_states": out, "next_carry": out * 1.2}


class _CarryHooks(StackHooks[_StaticMetaOnly, _DynamicCarry]):
    def __init__(self, init_carry: torch.Tensor, meta_tensor: torch.Tensor) -> None:
        self.init_carry = init_carry
        self.meta_tensor = meta_tensor

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, _StaticMetaOnly("meta", self.meta_tensor), _DynamicCarry(self.init_carry)

    def layer_kwargs(
        self, layer_idx: int, static_meta: _StaticMetaOnly | None, carry: _DynamicCarry | None
    ) -> dict[str, Any]:
        assert static_meta is not None and static_meta.tag == "meta"
        return {"carry_t": carry.t if carry is not None else None}

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: dict[str, Any],
        static_meta: _StaticMetaOnly | None,
        carry: _DynamicCarry | None,
    ) -> tuple[torch.Tensor, _DynamicCarry]:
        return hidden_states, _DynamicCarry(layer_out["next_carry"])


class TestStackHooksContract:
    """StackHooks 默认行为契约。"""

    def test_default_stack_hooks_are_passthrough(self):
        # 验证默认 StackHooks 各钩子返回恒等直通值
        hooks: StackHooks[Any, Any] = StackHooks()
        h = torch.randn(2, 3, 4)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 3, dtype=torch.long),), device="cpu")
        h_out, meta, carry = hooks.before_stack(h, seq_ctx)
        assert h_out is h and meta is None and carry is None
        assert hooks.layer_kwargs(0, meta, carry) == {}
        assert hooks.offload_tensors_for_layer(0, h, carry) == []
        out2, c2 = hooks.after_layer(0, h, {"hidden_states": h}, meta, carry)
        assert out2 is h and c2 is carry
        assert hooks.after_stack(h, meta, c2) is h

    def test_layer_schedule_identity_and_chinese_docstring(self):
        # 验证 layer_schedule 默认返回同一 Sequence 对象（零开销恒等）且说明预留用途
        hooks: StackHooks[Any, Any] = StackHooks()
        keys = ["0", "1", "2"]
        assert hooks.layer_schedule(keys) is keys
        assert StackHooks.layer_schedule.__doc__

    @unittest.skipUnless(torch.cuda.is_available(), reason="requires CUDA")
    def test_micro_batch_layer_kwargs_union_missing_key_in_first_mb(self):
        # 验证微批 0 的 layer_kwargs 为 {} 时仍按键并集合并，层收到 [None, value] 而不是丢弃该键

        class _AsymKwHooks(StackHooks[str, None]):
            def __init__(self, value: torch.Tensor) -> None:
                self.value = value
                self.calls = 0

            def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
                tag = "mb0" if self.calls == 0 else "mb1"
                self.calls += 1
                return hidden_states, tag, None

            def layer_kwargs(self, layer_idx: int, static_meta: str | None, carry: None) -> dict[str, Any]:
                if static_meta == "mb0":
                    return {}
                return {"extra_bias": self.value}

        class _KwCaptureLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.received: Any = "NOT_CALLED"

            def forward(
                self,
                hidden_states: list[torch.Tensor],
                *,
                seq_ctx: Any,
                position_embeddings: Any,
                extra_bias: Any = "MISSING",
            ) -> dict[str, Any]:
                assert isinstance(hidden_states, list)
                self.received = extra_bias
                return {"hidden_states": [h * 1.0 for h in hidden_states]}

        model = _build_tiny_moe(num_hidden_layers=2, first_k_dense_replace=2)
        model.config.first_k_dense_replace = 2
        l0, l1 = _KwCaptureLayer(), _KwCaptureLayer()
        model.layers = nn.ModuleDict({"0": l0, "1": l1})

        value = torch.randn(2, device="cuda")
        model.stack_hooks = _AsymKwHooks(value)
        h0 = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
        h1 = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long, device="cuda"),), device="cuda")
        pos = model.rotary_emb(h0, seq_ctx.position_ids)
        model._micro_batch_decoder_stack(
            hidden_states_list=[h0, h1],
            position_embeddings_list=[pos, pos],
            seq_ctx_list=[seq_ctx, seq_ctx],
            router_logits_list=[{}, {}],
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(4, device="cuda"),
            non_pad_token=4,
            num_tokens_global=None,
            z_world_size=1,
        )

        for layer in (l0, l1):
            assert isinstance(layer.received, list), f"key dropped or wrong type: {layer.received}"
            assert len(layer.received) == 2
            assert layer.received[0] is None
            assert torch.equal(layer.received[1], value)


class TestStackHooksACAndCarry:
    """StackHooks 与重入 AC / MTP 顺序交互测试。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_reentrant_ac_namedtuple_carry_grad_and_static_meta_no_replace(self):
        # 验证 DynamicCarry(NamedTuple) 跨重入 AC 层梯度与非 checkpoint 参考一致，StaticMeta 非 PyTree 且不触发 dataclasses.replace
        torch.manual_seed(123)
        model = _build_tiny_moe(num_hidden_layers=3, first_k_dense_replace=3)
        model.config.first_k_dense_replace = 3

        layer_sds = []
        for _ in range(3):
            layer = _CarryTestLayer(32).cuda().to(torch.bfloat16)
            nn.init.normal_(layer.lin.weight, std=0.05)
            layer_sds.append({k: v.detach().clone() for k, v in layer.state_dict().items()})

        meta_tensor = torch.randn(32, device="cuda", dtype=torch.bfloat16)
        meta_obj = _StaticMetaOnly("m", meta_tensor)
        meta_leaves, _ = tree_flatten(meta_obj)
        assert len(meta_leaves) == 1 and meta_leaves[0] is meta_obj
        assert not dataclasses.is_dataclass(_StaticMetaOnly) and hasattr(_StaticMetaOnly, "__slots__")

        seq_ctx = SequenceContext.from_input_ids((torch.arange(1, 9, device="cuda").view(1, 8),), device="cuda")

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
                nonpad_indices=torch.arange(8, device="cuda"),
                non_pad_token=8,
                num_tokens_global=None,
                z_world_size=1,
            )

        # 1) 重入 AC 路径
        ac_layers = []
        for i in range(3):
            layer = _CarryTestLayer(32).cuda().to(torch.bfloat16)
            layer.load_state_dict(layer_sds[i])
            ac_layers.append(apply_activation_checkpointing(layer, preserve_rng_state=True))
        model.layers = nn.ModuleDict({str(i): ac_layers[i] for i in range(3)})
        init_carry_ac = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        carry_leaves, _ = tree_flatten(_DynamicCarry(init_carry_ac))
        assert carry_leaves == [init_carry_ac]
        model.stack_hooks = _CarryHooks(init_carry_ac, meta_tensor)

        orig_replace = dataclasses.replace

        def spy_replace(obj, *args, **kwargs):
            assert not isinstance(obj, _StaticMetaOnly), "StaticMeta must never go through dataclasses.replace"
            return orig_replace(obj, *args, **kwargs)

        with mock.patch("dataclasses.replace", side_effect=spy_replace):
            h_ac = run_stack()
            h_ac.float().square().mean().backward()
        assert init_carry_ac.grad is not None and init_carry_ac.grad.abs().sum() > 0

        # 2) 非 checkpoint 参考路径（同权重、同输入、同初始 carry）
        eager_layers = []
        for i in range(3):
            layer = _CarryTestLayer(32).cuda().to(torch.bfloat16)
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
        carry_in: torch.Tensor | None = None,
        extra_token: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        x = hidden_states * (carry_in if carry_in is not None else 1.0)
        out = self.lin(x)
        return {"hidden_states": out, "extra_token": extra_token}


class _LastConsumerOffloadHooks(StackHooks[None, torch.Tensor]):
    """Carry is consumed by layers 0..2 (last consumer = 2); extra buffer offloaded at layer 3 creates a following window."""

    def __init__(self, carry: torch.Tensor, extra3: torch.Tensor, enabled: bool = True) -> None:
        self.carry = carry
        self.extra3 = extra3
        self.enabled = enabled

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, None, self.carry

    def layer_kwargs(self, layer_idx: int, static_meta: None, carry: torch.Tensor | None) -> dict[str, Any]:
        return {
            "carry_in": carry if layer_idx < 3 else None,
            "extra_token": self.extra3 if layer_idx == 3 else None,
        }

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
        layer_out: dict[str, Any],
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

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: Any,
    ) -> Any:
        ctx_list = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]

        def pre_fn(i: int, h: torch.Tensor) -> PreMoEOutput[torch.Tensor]:
            normed = self.norm(h)
            rr = self.mlp.route(normed, ctx_list[i])
            return PreMoEOutput(ffn_input=normed, router_results=rr, carry=h)

        def post_fn(i: int, routed: torch.Tensor, shared: torch.Tensor | None, carry: torch.Tensor) -> torch.Tensor:
            return carry + routed + (shared if shared is not None else 0.0)

        return self.mlp.execute(
            hidden_states,
            pre_fn=pre_fn,
            post_fn=post_fn,
            pack_fn=lambda h, rr, c: {
                "hidden_states": h,
                "router_logits": rr["logits"],
                "router_weights": rr["router_weights"],
                "router_topk_ids": rr["topk_ids"],
            },
        )


class TestMoEBackboneInputsEmbedsAndDiscovery:
    """MoE 主干 inputs_embeds 优先级与新旧 MoE 组件发现测试。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_inputs_embeds_priority_single_and_microbatch_keeps_input_ids(self):
        # 验证 input_ids 与 inputs_embeds 同时存在时优先用 inputs_embeds，且 seq_ctx.input_ids 内容与对象不变
        model = _build_tiny_moe(num_hidden_layers=2, first_k_dense_replace=1)
        torch.manual_seed(5)
        ids = torch.randint(0, 64, (1, 8), device="cuda")
        seq = SequenceContext.from_input_ids((ids,), device="cuda")
        orig_ids = seq.input_ids
        emb = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16) * 3.0
        seq_both = seq.copy(inputs_embeds=emb)
        seq_only_emb = seq.copy(input_ids=None, inputs_embeds=emb)
        seq_only_ids = seq.copy(inputs_embeds=None)

        data = {"seq_ctx": seq_both, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out_both = model(seq_ctx=seq_both, loss_ctx=loss_ctx)
        out_only_emb = model(seq_ctx=seq_only_emb, loss_ctx=loss_ctx)
        out_only_ids = model(seq_ctx=seq_only_ids, loss_ctx=loss_ctx)
        torch.testing.assert_close(out_both.logits.float(), out_only_emb.logits.float(), atol=1e-5, rtol=1e-5)
        assert not torch.allclose(out_both.logits.float(), out_only_ids.logits.float(), atol=1e-2)
        assert seq_both.input_ids is orig_ids
        assert torch.equal(seq_both.input_ids, ids)

        # 微批路径同样优先 inputs_embeds（换成支持微批 list 且不依赖异步通信的 MoE 形探针层）
        class _MBProbeLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.5, device="cuda", dtype=torch.bfloat16))

            def forward(self, hidden_states, *, seq_ctx, position_embeddings):
                assert isinstance(hidden_states, list)
                outs = [h * self.scale for h in hidden_states]
                bsz, slen = outs[0].shape[:2]
                n = bsz * slen
                e = 4
                return {
                    "hidden_states": outs,
                    "router_logits": [torch.ones(n, e, device=h.device, dtype=torch.float32) for h in outs],
                    "router_weights": [torch.full((n, e), 0.25, device=h.device, dtype=torch.float32) for h in outs],
                    "router_topk_ids": [torch.zeros(n, 2, device=h.device, dtype=torch.long) for h in outs],
                }

        model.layers = nn.ModuleDict({"0": _MBProbeLayer().cuda(), "1": _MBProbeLayer().cuda()})
        model.config.first_k_dense_replace = 0

        seqs_both = [seq_both.copy(), seq_both.copy()]
        seqs_emb = [seq_only_emb.copy(), seq_only_emb.copy()]
        batch_both = [{"seq_ctx": s, "shifted_labels": ids.clone()} for s in seqs_both]
        batch_emb = [{"seq_ctx": s, "shifted_labels": ids.clone()} for s in seqs_emb]
        lc_both = model.build_loss_ctx_batch(batch_both, sp_mesh=None)
        lc_emb = model.build_loss_ctx_batch(batch_emb, sp_mesh=None)
        m_out_both = model(seq_ctx=seqs_both, loss_ctx=lc_both)
        m_out_emb = model(seq_ctx=seqs_emb, loss_ctx=lc_emb)
        torch.testing.assert_close(m_out_both.loss.float(), m_out_emb.loss.float(), atol=1e-4, rtol=1e-4)
        for s in seqs_both:
            assert torch.equal(s.input_ids, ids)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_moe_discovery_bias_recv_hook_freeze_and_grad_scale(self):
        # 验证同一 MoE 模型内混合 MoEDecoderLayer 与 MoEFFN(layer.mlp) 时各类组件发现与更新接口全部生效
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
        model = MoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()
        torch.manual_seed(99)
        mlp_layer = (
            _MoEFFNWrapperLayer(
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
            )
            .cuda()
            .to(torch.bfloat16)
        )
        for p in mlp_layer.parameters():
            torch.nn.init.normal_(p, std=0.02)
        model.layers["2"] = mlp_layer

        blocks = dict(model.iter_moe_blocks())
        assert "layers.0.experts" in blocks and "layers.2.mlp.experts" in blocks
        assert all(isinstance(b, MoEBlock) for b in blocks.values())
        assert set(dict(module_iter_moe_blocks(model)).keys()) == set(blocks.keys())
        ffns = dict(model.iter_moe_ffns())
        assert set(dict(module_iter_moe_ffns(model)).keys()) == set(ffns.keys())
        assert list(ffns.keys()) == ["layers.2.mlp"]

        hook = lambda n: None  # noqa: E731
        model._set_recv_tokens_hook(hook)
        assert model.layers["0"].recv_tokens_hook is hook
        assert model.layers["2"].mlp.recv_tokens_hook is hook
        model._set_recv_tokens_hook(None)
        assert model.layers["0"].recv_tokens_hook is None and model.layers["2"].mlp.recv_tokens_hook is None

        model.freeze_routers(True)
        assert not model.layers["0"].gate.weight.requires_grad
        assert not model.layers["2"].mlp.gate.weight.requires_grad
        model.freeze_routers(False)
        assert model.layers["0"].gate.weight.requires_grad
        assert model.layers["2"].mlp.gate.weight.requires_grad
        model.config.freeze_routers = False

        # update_bias 同时更新 legacy layer.gate 和 MoEFFN mlp.gate 的 e_score_correction_bias
        legacy_bias_before = model.layers["0"].gate.router.e_score_correction_bias.detach().clone()
        ffn_bias_before = model.layers["2"].mlp.gate.router.e_score_correction_bias.detach().clone()
        counts = torch.zeros((3, 4), dtype=torch.float32, device="cuda")
        expected = torch.full((3, 4), 1.0, dtype=torch.float32, device="cuda")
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
        seq_ctx = SequenceContext.from_input_ids((torch.randint(0, 64, (1, 8), device="cuda"),), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": torch.randint(0, 64, (1, 8), device="cuda")}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        out.loss.backward()
        assert torch.isfinite(out.loss)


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
        out.loss.float().backward()
        model.scale_and_reduce_grad()
        assert torch.isfinite(out.loss)
        for _, ffn in model.iter_moe_ffns():
            assert ffn.gate.weight.grad is not None

        dist.barrier()
        dist.destroy_process_group(pg)
