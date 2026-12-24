"""Qwen3VL / GLM-5.2 / GLM-5.3 迁移到 StackHooks 后的数值与行为奇偶测试索引。

TestMigratedStackHooksModels:
  - test_qwen3vl_deepstack_matches_manual_layer_loop: Qwen3VLTextMoE 的 DeepStack 经 StackHooks 注入与手动逐层参考完全一致
  - test_qwen3vl_deepstack_none_equals_base_moe_forward: 无 DeepStack 时 Qwen3VLTextMoE 行为与基类 MoE._forward 一致且已移除 _forward 覆写
  - test_qwen3vl_deepstack_extra_matches_legacy_fields_bitwise: extras 中 DeepStackExtra 优先于旧顶层字段且前向输出与全部梯度逐位一致
  - test_glm52_dsa_single_and_microbatch_match_manual: GLM-5.2 DSA 共享经 StackHooks 在单批与微批下与手动参考一致
  - test_glm52_dsa_offload_only_at_last_consumers: GLM-5.2 DSA offload_tensors_for_layer 严格守末消费者约束
  - test_glm53_mhc_expand_collapse_matches_manual_and_supports_backward: GLM-5.3 mHC 4 流展开/折叠与手动参考一致且前反向正常
"""

import pytest
import torch

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.moe.glm52.dsa_mla import DSAMLAConfig
from xtuner.v1.model.moe.glm52.dsa_topk_sharing import dsa_topk_source_layer
from xtuner.v1.model.moe.glm52.glm52 import Glm52MoE, Glm52MoEConfig
from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoE, Glm53TextMoEConfig, MHCStackHooks
from xtuner.v1.model.moe.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.model.moe.qwen3 import Qwen3MoEConfig
from xtuner.v1.model.moe.qwen3vl_text import Qwen3VLTextMoE, _deepstack_process
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer.mhc import MHCConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig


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


class TestMigratedStackHooksModels:
    """三个已迁移模型在 StackHooks 上的前向/反向与参考路径奇偶测试。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3vl_deepstack_matches_manual_layer_loop(self):
        # 验证 DeepStack 注入与手动逐层循环完全一致，且输入同时含 input_ids 与 inputs_embeds 时优先用后者
        torch.manual_seed(7)
        cfg = _tiny_qwen3vl_cfg()
        model = Qwen3VLTextMoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()

        ids = torch.randint(0, 64, (1, 12), device="cuda")
        seq_base = SequenceContext.from_input_ids((ids,), device="cuda")
        emb = torch.randn(1, 12, 32, device="cuda", dtype=torch.bfloat16)
        mask = torch.zeros(1, 12, dtype=torch.bool, device="cuda")
        mask[0, [2, 5, 7]] = True
        visual_embeds = [torch.randn(3, 32, device="cuda", dtype=torch.bfloat16) * 0.5 for _ in range(2)]
        seq_ctx = seq_base.copy(inputs_embeds=emb, deepstack_visual_embeds=visual_embeds, visual_pos_masks=mask)
        assert seq_ctx.input_ids is not None

        data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out.loss is not None

        # 手动参考循环（不依赖 StackHooks，逐层显式加 DeepStack）
        h = emb.clone()
        pos = model.rotary_emb(h, seq_ctx.position_ids)
        nonpad = torch.nonzero(seq_ctx.mask, as_tuple=True)[1]
        for idx_str, layer in model.layers.items():
            lidx = int(idx_str)
            res = layer(h, position_embeddings=pos, seq_ctx=seq_ctx)
            h = res["hidden_states"]
            if lidx >= cfg.first_k_dense_replace:
                h = model.aux_loss.accumulate(
                    selected_router_weights=res["router_weights"].index_select(0, nonpad).contiguous().float(),
                    selected_router_logits=res["router_logits"].index_select(0, nonpad).contiguous().float(),
                    selected_experts=res["router_topk_ids"].index_select(0, nonpad).contiguous(),
                    hidden_states=h,
                    balancing_ctx=None,
                    z_ctx=None,
                    num_tokens_local=nonpad.numel(),
                    num_tokens_global=None,
                    world_size=1,
                )
            if lidx < len(visual_embeds):
                h = _deepstack_process(h, mask, visual_embeds[lidx])
        loss_ref, (logits_ref, _) = model.lm_head(model.norm(h), loss_ctx["lm"])

        torch.testing.assert_close(out.logits.float(), logits_ref.float(), atol=1e-5, rtol=1e-5)
        assert out.loss is not None
        torch.testing.assert_close(out.loss.float(), loss_ref.float(), atol=1e-5, rtol=1e-5)

        # 验证 DeepStack 确实起作用（与无 DeepStack 输出不同）且原 seq_ctx.input_ids 未被改写
        seq_no_ds = seq_base.copy(inputs_embeds=emb, deepstack_visual_embeds=None, visual_pos_masks=None)
        loss_ctx_nd = model.build_loss_ctx_batch(
            [{"seq_ctx": seq_no_ds, "shifted_labels": ids.clone()}], sp_mesh=None
        )[0]
        out_nd = model(seq_ctx=seq_no_ds, loss_ctx=loss_ctx_nd)
        assert out_nd.loss is not None and abs(out.loss.item() - out_nd.loss.item()) > 1e-5
        assert torch.equal(seq_ctx.input_ids, ids)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3vl_deepstack_none_equals_base_moe_forward(self):
        # 验证无 DeepStack 时迁移后的 Qwen3VLTextMoE 与基类 MoE._forward 输出逐位一致且 _forward 覆写已删除
        assert "_forward" not in Qwen3VLTextMoE.__dict__
        torch.manual_seed(21)
        model = Qwen3VLTextMoE(_tiny_qwen3vl_cfg()).cuda().to(torch.bfloat16)
        model.init_weights()
        ids = torch.randint(0, 64, (1, 12), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]

        out_migrated = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        out_base = MoE._forward(model, seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out_migrated.loss is not None and out_base.loss is not None
        torch.testing.assert_close(out_migrated.loss, out_base.loss, atol=0, rtol=0)
        torch.testing.assert_close(out_migrated.logits, out_base.logits, atol=0, rtol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_qwen3vl_deepstack_extra_matches_legacy_fields_bitwise(self):
        # 验证 extras["deepstack"] 优先于旧顶层字段且与纯旧字段路径的输出、参数梯度、输入梯度逐位一致
        # 示例:
        #   legacy: deepstack_visual_embeds=ds, visual_pos_masks=mask
        #   extra:  with_extra("deepstack", DeepStackExtra(ds, mask))（同时给旧字段塞 0 干扰也应忽略）
        torch.manual_seed(77)
        cfg = _tiny_qwen3vl_cfg()
        model = Qwen3VLTextMoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()

        ids = torch.randint(0, 64, (1, 12), device="cuda")
        seq_base = SequenceContext.from_input_ids((ids,), device="cuda")
        base_emb = torch.randn(1, 12, 32, device="cuda", dtype=torch.bfloat16)
        mask = torch.zeros(1, 12, dtype=torch.bool, device="cuda")
        mask[0, [1, 4, 8]] = True
        base_visual = [torch.randn(3, 32, device="cuda", dtype=torch.bfloat16) * 0.5 for _ in range(2)]

        def run(use_extra: bool):
            model.zero_grad(set_to_none=True)
            emb = base_emb.clone().requires_grad_(True)
            ds = [v.clone().requires_grad_(True) for v in base_visual]
            if use_extra:
                extra = DeepStackExtra(visual_embeds=ds, visual_pos_masks=mask.clone())
                seq_ctx = seq_base.copy(
                    inputs_embeds=emb,
                    deepstack_visual_embeds=[torch.zeros_like(v) for v in base_visual],
                    visual_pos_masks=mask,
                ).with_extra("deepstack", extra)
            else:
                seq_ctx = seq_base.copy(inputs_embeds=emb, deepstack_visual_embeds=ds, visual_pos_masks=mask)
            data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
            loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
            out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
            assert out.loss is not None
            out.loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            return out.logits.detach().clone(), out.loss.detach().clone(), grads, emb.grad, [v.grad for v in ds]

        logits_l, loss_l, pgrads_l, emb_grad_l, vis_grads_l = run(False)
        logits_e, loss_e, pgrads_e, emb_grad_e, vis_grads_e = run(True)
        torch.testing.assert_close(logits_e, logits_l, atol=0, rtol=0)
        torch.testing.assert_close(loss_e, loss_l, atol=0, rtol=0)
        assert len(pgrads_e) > 0 and set(pgrads_l) == set(pgrads_e)
        for name in pgrads_l:
            assert torch.equal(pgrads_e[name], pgrads_l[name]), f"param grad mismatch: {name}"
        assert emb_grad_l is not None and emb_grad_e is not None and torch.equal(emb_grad_e, emb_grad_l)
        for ge, gl in zip(vis_grads_e, vis_grads_l):
            assert ge is not None and gl is not None and torch.equal(ge, gl) and ge.abs().sum() > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_glm52_dsa_single_and_microbatch_match_manual(self):
        # 验证 GLM-5.2 DSA 跨层共享在 StackHooks 下单批与微批均与手动显式 dsa_topk_ids 传递一致
        assert "_call_decoder_layer" not in Glm52MoE.__dict__
        torch.manual_seed(31)
        cfg = _tiny_glm52_cfg()
        model = Glm52MoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()

        ids = torch.randint(0, 64, (1, 16), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]

        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out.loss is not None
        out.loss.float().backward()
        assert any(p.grad is not None for p in model.parameters())

        def manual_single(h: torch.Tensor, sctx: SequenceContext) -> torch.Tensor:
            pos = model.rotary_emb(h, sctx.position_ids)
            dsa_ids = None
            nonpad = torch.nonzero(sctx.mask, as_tuple=True)[1]
            for idx_str, layer in model.layers.items():
                lidx = int(idx_str)
                src = dsa_topk_source_layer(
                    layer_idx=lidx,
                    indexer_types=cfg.attention.indexer_types,
                    index_skip_topk_offset=cfg.attention.index_skip_topk_offset,
                    index_topk_freq=cfg.attention.index_topk_freq,
                )
                feed_ids = None if src == lidx else dsa_ids
                res = layer(h, position_embeddings=pos, seq_ctx=sctx, dsa_topk_ids=feed_ids)
                h = res["hidden_states"]
                dsa_ids = res["dsa_topk_ids"]
                if lidx >= cfg.first_k_dense_replace:
                    h = model.aux_loss.accumulate(
                        selected_router_weights=res["router_weights"].index_select(0, nonpad).contiguous().float(),
                        selected_router_logits=res["router_logits"].index_select(0, nonpad).contiguous().float(),
                        selected_experts=res["router_topk_ids"].index_select(0, nonpad).contiguous(),
                        hidden_states=h,
                        balancing_ctx=None,
                        z_ctx=None,
                        num_tokens_local=nonpad.numel(),
                        num_tokens_global=None,
                        world_size=1,
                    )
            return h

        emb = model.embed_tokens(ids).detach()
        pos = model.rotary_emb(emb, seq_ctx.position_ids)
        h_stack = model._decoder_stack(
            hidden_states=emb,
            position_embeddings=pos,
            seq_ctx=seq_ctx,
            output={},
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16, device="cuda"),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        h_manual = manual_single(emb, seq_ctx)
        torch.testing.assert_close(h_stack.float(), h_manual.float(), atol=1e-4, rtol=1e-4)

        # 微批：使用不依赖 async dispatcher 的探针层验证微批栈循环对 layer_kwargs/carry/after_layer 的合并
        class _DSAProbeLayer(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, hidden_states, *, seq_ctx, position_embeddings, dsa_topk_ids=None):
                if isinstance(hidden_states, list):
                    outs, ids_out = [], []
                    for i, h in enumerate(hidden_states):
                        d = None if dsa_topk_ids is None else dsa_topk_ids[i]
                        out = h * self.scale + (d.float().to(h.dtype) * 0.01 if d is not None else 0.0)
                        outs.append(out)
                        ids_out.append(out + 100.0)
                    return {"hidden_states": outs, "dsa_topk_ids": ids_out}
                d = dsa_topk_ids
                out = hidden_states * self.scale + (d.float().to(hidden_states.dtype) * 0.01 if d is not None else 0.0)
                return {"hidden_states": out, "dsa_topk_ids": out + 100.0}

        model.layers = torch.nn.ModuleDict({str(i): _DSAProbeLayer(1.0 + i) for i in range(4)})
        model.config.first_k_dense_replace = 4

        h_a = torch.randn(1, 16, 128, device="cuda", dtype=torch.float32)
        h_b = torch.randn(1, 16, 128, device="cuda", dtype=torch.float32)
        seq_b = SequenceContext.from_input_ids((ids.flip(-1),), device="cuda")
        h_mb = model._micro_batch_decoder_stack(
            hidden_states_list=[h_a.clone(), h_b.clone()],
            position_embeddings_list=[pos, pos],
            seq_ctx_list=[seq_ctx, seq_b],
            router_logits_list=[{}, {}],
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16, device="cuda"),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        ref_a = model._decoder_stack(
            hidden_states=h_a.clone(),
            position_embeddings=pos,
            seq_ctx=seq_ctx,
            output={},
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16, device="cuda"),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        ref_b = model._decoder_stack(
            hidden_states=h_b.clone(),
            position_embeddings=pos,
            seq_ctx=seq_b,
            output={},
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16, device="cuda"),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        torch.testing.assert_close(h_mb[0], ref_a, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(h_mb[1], ref_b, atol=1e-6, rtol=1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_glm52_dsa_offload_only_at_last_consumers(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 Glm52 DSA offload 钩子只在末消费者层返回输入 carry，且 layer_kwargs 在 source 层传 None
        monkeypatch.setenv("XTUNER_DSA_TOPK_OFFLOAD", "1")
        cfg = _tiny_glm52_cfg()
        model = Glm52MoE(cfg).cuda().to(torch.bfloat16)
        hooks = model.stack_hooks
        carry = torch.randn(1, 16, 8, device="cuda")
        h = torch.randn(1, 16, 64, device="cuda")
        source_layers = model._dsa_topk_source_layers

        for lidx in range(cfg.num_hidden_layers):
            offs = hooks.offload_tensors_for_layer(lidx, h, carry)
            kw = hooks.layer_kwargs(lidx, None, carry)
            if source_layers[lidx] == lidx:
                assert kw["dsa_topk_ids"] is None
            else:
                assert kw["dsa_topk_ids"] is carry

            expected_offload = lidx in model._dsa_topk_last_consumers and source_layers[lidx] != lidx
            assert (len(offs) > 0) == expected_offload
            if expected_offload:
                assert offs == [carry]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_glm53_mhc_expand_collapse_matches_manual_and_supports_backward(self):
        # 验证 MHCStackHooks 展开/折叠与手动 expand/mean 参考一致，after_stack 后归一化与反向梯度正常
        assert "_decoder_stack" not in Glm53TextMoE.__dict__
        assert "_micro_batch_decoder_stack" not in Glm53TextMoE.__dict__
        torch.manual_seed(55)
        cfg = _tiny_glm53_cfg()
        model = Glm53TextMoE(cfg).cuda().to(torch.bfloat16)
        model.init_weights()

        ids = torch.randint(0, 64, (1, 16), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]

        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.float().backward()
        assert any(p.grad is not None for p in model.parameters())

        emb = model.embed_tokens(ids).detach()
        pos = model.rotary_emb(emb, seq_ctx.position_ids)
        hooks: MHCStackHooks = model.stack_hooks
        streams, _, _ = hooks.before_stack(emb, seq_ctx)
        assert streams.shape == (1, 16, 4, 64)
        for layer in model.layers.values():
            streams = layer(streams, position_embeddings=pos, seq_ctx=seq_ctx)["hidden_states"]
        collapsed_ref = hooks.after_stack(streams, None, None)
        assert collapsed_ref.shape == (1, 16, 64)
        torch.testing.assert_close(collapsed_ref, streams.mean(dim=-2))

        h_stack = model._decoder_stack(
            hidden_states=emb,
            position_embeddings=pos,
            seq_ctx=seq_ctx,
            output={},
            keep_router=False,
            balancing_ctx=None,
            z_ctx=None,
            nonpad_indices=torch.arange(16, device="cuda"),
            non_pad_token=16,
            num_tokens_global=None,
            z_world_size=1,
        )
        torch.testing.assert_close(h_stack.float(), collapsed_ref.float(), atol=1e-5, rtol=1e-5)
