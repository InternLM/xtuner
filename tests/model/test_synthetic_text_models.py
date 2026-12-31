"""Tier 1 ``SyntheticModelConformanceSuite`` 纯文本模型合成冒烟与模型专属契约门禁测试。

- TestQwen2DenseConformance / TestQwen3DenseConformance / TestQwen3MoEConformance
  - 继承 SyntheticModelConformanceSuite 门禁；另测 qkv_bias、qk_norm 映射与 FoPE persistent buffer 门禁
- TestDeepSeekV3Conformance
  - 继承 SyntheticModelConformanceSuite 门禁；另测 first_k_dense 与 fp32 e_score_correction_bias
- TestGptOssMoEConformance
  - 继承 SyntheticModelConformanceSuite 门禁；另测 sink 切片 SP CPU 契约
- TestQwen3_5DenseConformance / TestQwen3_5MoEConformance / TestQwen3_5SplitMoEConformance
  - 继承 SyntheticModelConformanceSuite 门禁；GDN 前向相关门禁在 CUDA 上执行，另测 stacked/split 偏置与混合 compile 降级
- TestGlm52MoEConformance
  - 继承 SyntheticModelConformanceSuite 门禁；另测跨层 dsa_topk_sharing
- TestGlm53TextMoEConformance
  - 继承 SyntheticModelConformanceSuite 门禁；另测 HyperConnection/NoPE/shared MTP
- TestDeepseekV41MetaDeviceContract
  - test_deepseek_v41_meta_zero_cuda_subprocess DeepseekV41Config/DeepseekV41NoAuxRouter meta 构建参数与持久 buffer 全 meta 且子进程零 CUDA 初始化
- 模型专属行为测试
  - TestQwen2DenseConformance::test_qkv_bias_and_layer_contract, TestQwen3DenseConformance::test_qk_norm_and_adapter_mapping
  - TestQwen3MoEConformance::test_fope_persistent_buffers_fp32_roundtrip, TestDeepSeekV3Conformance::test_first_k_dense_and_fp32_e_score_correction_bias
  - TestGptOssMoEConformance::test_sink_slice_for_sp_cpu_contract, TestQwen3_5DenseConformance::test_hybrid_compile_auto_downgrade_targets
  - TestQwen3_5MoEConformance::test_domino_micro_batch_loss_and_grad_parity, TestQwen3_5MoEConformance::test_stacked_and_split_expert_bias_and_mtp_mapping
  - TestQwen3_5SplitMoEConformance::test_domino_micro_batch_loss_and_grad_parity, TestQwen3_5SplitMoEConformance::test_hybrid_compile_auto_downgrade_on_split
  - TestGlm52MoEConformance::test_cross_layer_dsa_topk_sharing_eager_domino_ac, TestGlm53TextMoEConformance::test_hyperconnection_nope_and_shared_mtp_contract
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from model._synthetic_smoke_builders import (
    _build_model_for_spec,
    _dsv3_cfg,
    _fill_deterministic,
    _glm52_cfg,
    _glm53_text_cfg,
    _is_fla_guard_error,
    _q3moe_cfg,
    _q35_dense_cfg,
    _q35_moe_cfg,
    _q35_split_cfg,
    _save_hf_compat,
    _scalar_loss,
    _text_sample,
)
from model.test_synthetic_vlm_models import _make_spec
from safetensors import safe_open

from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSuite,
)
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import (
    apply_activation_checkpointing,
    clean_checkpoint_fqn,
    unwrap_checkpoint,
)
from xtuner.v1.model.qwen3 import Qwen3MoEFoPEConfig
from xtuner.v1.module.decoder_layer import DenseMLP, MoEFFN, StandardDecoderLayer
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual.hyper_connection import HyperConnection
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.base import OpBackendConfig


class TestQwen2DenseConformance(SyntheticModelConformanceSuite):
    """Qwen2 Dense：M1/M2/M3、I2、I4、I5 编译+SP、I6 DCP 与 qkv_bias 契约。"""

    SPEC = _make_spec(key="qwen2", name="Qwen2Dense", supports_sp=True, sp_key="qwen2")

    def test_qkv_bias_and_layer_contract(self) -> None:
        # 验证 Qwen2 全部层为 StandardDecoderLayer + DenseMLP，qkv bias 运行时键与 HF 键一致映射
        model: Any = _build_model_for_spec(self.SPEC, self.SPEC.seed)
        assert all(
            isinstance(layer, StandardDecoderLayer) and isinstance(layer.mlp, DenseMLP)
            for layer in model.layers.values()
        )
        for proj in ("q_proj", "k_proj", "v_proj"):
            key = f"layers.0.self_attn.{proj}.bias"
            assert key in model.state_dict()
            assert model.checkpoint_io.to_hf_key_list(key) == [f"model.{key}"]


class TestQwen3DenseConformance(SyntheticModelConformanceSuite):
    """Qwen3 Dense：M1/M2/M3、I2、I4、I5 编译+SP、I6 DCP 与 qk_norm 契约。"""

    SPEC = _make_spec(key="qwen3", name="Qwen3Dense", supports_sp=True, sp_key="qwen3")

    def test_qk_norm_and_adapter_mapping(self) -> None:
        # 验证 Qwen3 q_norm/k_norm 参数存在且经 StandardHFWeightAdapter 映射到 HF q_norm/k_norm 键
        model: Any = _build_model_for_spec(self.SPEC, self.SPEC.seed)
        for name in ("q_norm", "k_norm"):
            key = f"layers.0.self_attn.{name}.weight"
            assert key in model.state_dict()
            assert model.checkpoint_io.to_hf_key_list(key) == [f"model.{key}"]


class TestQwen3MoEConformance(SyntheticModelConformanceSuite):
    """Qwen3 MoE：M1/M2/M3、I2、I3 Domino、I4、I5 编译+SP+EP、I6 与 FoPE 缓冲门禁。"""

    SPEC = _make_spec(
        key="qwen3_moe",
        name="Qwen3MoE",
        supports_domino=True,
        supports_sp=True,
        supports_ep=True,
        sp_key="qwen3_moe",
        ep_key="qwen3_moe",
    )

    def test_fope_persistent_buffers_fp32_roundtrip(self) -> None:
        # 验证 FoPE persistent sin_coef/cos_coef 以 FP32 落盘到 model.rotary_emb.* 并 from_hf 字节级还原
        base = _q3moe_cfg()
        fope_cfg = Qwen3MoEFoPEConfig(
            **{k: getattr(base, k) for k in type(base).model_fields if k not in ("rope_parameters_cfg", "model_type")},
            model_type="qwen3_moe_fope",
            rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0, fope_init_factor=0.1),
        )
        model: Any = _fill_deterministic(fope_cfg.build())
        model.eval()
        assert model.precision.keeps_buffer("rotary_emb.sin_coef")
        assert model.precision.keeps_buffer("rotary_emb.cos_coef")
        with tempfile.TemporaryDirectory() as tmp:
            meta_src = Path(tmp) / "src_meta"
            meta_src.mkdir()
            (meta_src / "config.json").write_text(json.dumps({"model_type": "qwen3_moe_fope"}))
            model.set_hf(meta_src)
            out = Path(tmp) / "save1"
            with _save_hf_compat():
                model.save_hf(out, save_dtype=torch.bfloat16)
            tensors = {}
            for shard in out.glob("*.safetensors"):
                with safe_open(str(shard), framework="pt") as f:
                    for k in f.keys():
                        tensors[k] = f.get_tensor(k)
            assert tensors["model.rotary_emb.sin_coef"].dtype == torch.float32
            assert tensors["model.rotary_emb.cos_coef"].dtype == torch.float32
            m2: Any = fope_cfg.build()
            m2.from_hf(str(out), strict=True)
            torch.testing.assert_close(m2.rotary_emb.sin_coef.cpu(), model.rotary_emb.sin_coef.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(m2.rotary_emb.cos_coef.cpu(), model.rotary_emb.cos_coef.cpu(), rtol=0, atol=0)


class TestDeepSeekV3Conformance(SyntheticModelConformanceSuite):
    """DeepSeek-V3：M1、I2、GPU I3/I4/I5 编译+EP 与 I6；MLA 不支持 Ulysses SP。"""

    SPEC = _make_spec(
        key="dsv3",
        name="DeepSeekV3",
        supports_domino=True,
        supports_sp=False,
        supports_ep=True,
        ep_key="dsv3",
        cuda_only_forward=True,
    )

    def test_first_k_dense_and_fp32_e_score_correction_bias(self) -> None:
        # 验证 first_k_dense_replace 混合 DenseMLP/MoEFFN，NoAuxRouter e_score_correction_bias FP32 钉住并映射 HF 键
        model = _dsv3_cfg().build()
        assert isinstance(model.layers["0"].mlp, DenseMLP)
        assert isinstance(model.layers["1"].mlp, MoEFFN)
        bias_key = "layers.1.mlp.gate.router.e_score_correction_bias"
        buffers = dict(model.named_buffers())
        assert bias_key in buffers and buffers[bias_key].dtype == torch.float32
        assert model.precision.save_dtype(bias_key, torch.float32, is_buffer=True) == torch.float32
        assert model.checkpoint_io.to_hf_key_list(bias_key) == ["model.layers.1.mlp.gate.e_score_correction_bias"]


class TestGptOssMoEConformance(SyntheticModelConformanceSuite):
    """GPT-OSS：M1、I2、I3 Domino、I4、I5（with_sink=True 的 SP+EP+Compile）与 I6。"""

    SPEC = _make_spec(
        key="gpt_oss",
        name="GptOSS",
        supports_domino=True,
        supports_sp=True,
        supports_ep=True,
        sp_key="gpt_oss_sink",
        ep_key="gpt_oss",
    )

    def test_sink_slice_for_sp_cpu_contract(self) -> None:
        # 验证 GPT-OSS MHA 的 with_sink=True 配置与 slice_sinks_for_sp 头切分契约
        from xtuner.v1.ops.attn import slice_sinks_for_sp

        model: Any = _build_model_for_spec(self.SPEC, self.SPEC.seed)
        assert model.layers["0"].self_attn.with_sink is True
        sinks = torch.arange(8, dtype=torch.float32)
        torch.testing.assert_close(slice_sinks_for_sp(sinks, sp_rank=1, sp_size=2), torch.tensor([4.0, 5.0, 6.0, 7.0]))


class TestQwen3_5DenseConformance(SyntheticModelConformanceSuite):
    """Qwen3.5 Dense（GDN+MHA 混合）：GDN 前向门禁 GPU 执行、CPU 干净跳过；M1/I2/I6 与混合编译降级。"""

    SPEC = _make_spec(
        key="qwen3_5_dense",
        name="Qwen3_5Dense",
        cuda_only_forward=True,
        full_default_cfg_on_gpu=True,
        uses_gdn=True,
    )

    def test_hybrid_compile_auto_downgrade_targets(self) -> None:
        # 验证 Qwen3.5 默认编译目标避开 GDN forward 与整层 forward，且 GDN 层子树触发 fullgraph 自动降级
        from xtuner.v1.model.core.runtime_compile import _subtree_supports_fullgraph

        model = _q35_dense_cfg().build()
        assert not set(model.default_compile_cfg) & {
            "xtuner.v1.module.attention.gated_deltanet.GatedDeltaNet.forward",
            "xtuner.v1.module.decoder_layer.standard_decoder_layer.StandardDecoderLayer.forward",
        }
        l0 = model.layers["0"]
        l3 = model.layers["3"]
        assert type(l0.self_attn).__name__ == "GatedDeltaNet"
        assert type(l3.self_attn).__name__ == "MultiHeadAttention"
        assert not _subtree_supports_fullgraph(l0), "GDN layer subtree must report supports_fullgraph_compile=False"
        assert _subtree_supports_fullgraph(l3), "full-attention layer subtree must support fullgraph=True"
        method_fqn = f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}._before_mlp"
        model._maybe_enable_compile({method_fqn: {"fullgraph": True}})
        bound0 = l0.__dict__["_before_mlp"]
        bound3 = l3.__dict__["_before_mlp"]
        assert isinstance(bound0, types.MethodType) and isinstance(bound3, types.MethodType)
        assert bound0.__func__ is not bound3.__func__


def _check_stacked_and_split_mapping() -> None:
    # 验证 3D stacked、Split per_expert_split、stacked bias 与 mtp.* 映射差异及运行时 fused 键
    mtp = MTPConfig(num_layers=1)
    st_cfg = _q35_moe_cfg().model_copy(update={"mtp_config": mtp})
    sp_cfg = _q35_split_cfg().model_copy(update={"mtp_config": mtp})
    stacked: Any = _fill_deterministic(st_cfg.build())
    split: Any = _fill_deterministic(sp_cfg.build())
    st_hf = stacked.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
    sp_hf = split.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
    assert len(st_hf) == 1 and st_hf[0].endswith("experts.gate_up_proj")
    assert len(sp_hf) == 2 * 4 and sp_hf[0].endswith("experts.0.gate_proj.weight")
    assert "layers.0.mlp.experts.fused_w1w3.weight" in stacked.state_dict()
    assert "layers.0.mlp.experts.fused_w1w3.weight" in split.state_dict()
    # stacked gate/up/down bias 与 MTP 映射
    st_bias = stacked.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.bias")
    assert st_bias and st_bias[0].endswith("gate_up_proj_bias")
    sp_bias = split.checkpoint_io.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.bias")
    assert sp_bias and sp_bias[0].endswith("gate_up_proj_bias")
    mtp_q_st = stacked.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight")
    mtp_q_sp = split.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight")
    assert mtp_q_st and mtp_q_st[0].startswith("mtp.") and mtp_q_sp[0].startswith("mtp.")
    mtp_e_sp = split.checkpoint_io.to_hf_key_list("mtp_block.layers.0.decoder_layer.mlp.experts.fused_w1w3.weight")
    assert len(mtp_e_sp) == 2 * 4 and "mtp." in mtp_e_sp[0]


class TestQwen3_5MoEConformance(SyntheticModelConformanceSuite):
    """Qwen3.5 3D stacked MoE（含 stacked bias 与 mtp.*）：GDN 前向门禁 GPU 执行，布局契约 CPU
    执行。"""

    SPEC = _make_spec(
        key="qwen3_5_moe",
        name="Qwen3_5MoE",
        supports_domino=True,
        supports_ep=True,
        ep_key="qwen3_5_moe",
        cuda_only_forward=True,
        full_default_cfg_on_gpu=False,
        uses_gdn=True,
    )

    def test_domino_micro_batch_loss_and_grad_parity(self) -> None:
        # Domino 微批与单批 loss/梯度等价（外部 FLA #640 Triton 版本守卫拦截 GDN 反向时干净 SkipTest）
        try:
            super().test_domino_micro_batch_loss_and_grad_parity()
        except RuntimeError as exc:
            if _is_fla_guard_error(exc):
                raise unittest.SkipTest(str(exc)[:140]) from exc
            raise

    def test_stacked_and_split_expert_bias_and_mtp_mapping(self) -> None:
        # 验证 3D stacked 与 Split per_expert_split 专家键映射、stacked 偏置与 MTP 专家映射
        _check_stacked_and_split_mapping()


class TestQwen3_5SplitMoEConformance(SyntheticModelConformanceSuite):
    """Qwen3.5 Split MoE（per_expert_split）：GDN 前向门禁 GPU 执行、M1/I2/I6 CPU/GPU
    均执行。"""

    SPEC = _make_spec(
        key="qwen3_5_split",
        name="Qwen3_5SplitMoE",
        supports_domino=True,
        supports_ep=True,
        ep_key="qwen3_5_split",
        cuda_only_forward=True,
        full_default_cfg_on_gpu=False,
        uses_gdn=True,
    )

    def test_domino_micro_batch_loss_and_grad_parity(self) -> None:
        # Domino 微批与单批 loss/梯度等价（外部 FLA #640 Triton 版本守卫拦截 GDN 反向时干净 SkipTest）
        try:
            super().test_domino_micro_batch_loss_and_grad_parity()
        except RuntimeError as exc:
            if _is_fla_guard_error(exc):
                raise unittest.SkipTest(str(exc)[:140]) from exc
            raise

    def test_hybrid_compile_auto_downgrade_on_split(self) -> None:
        # 验证 Split 模型同样避开 GDN 整层编译目标
        model = _q35_split_cfg().build()
        assert (
            "xtuner.v1.module.decoder_layer.standard_decoder_layer.StandardDecoderLayer.forward"
            not in model.default_compile_cfg
        )


class TestGlm52MoEConformance(SyntheticModelConformanceSuite):
    """GLM-5.2：M1、I2、I3 Domino、I4、I5 编译、I6 与跨层 dsa_topk_sharing 门禁（tiny DSA 下
    supports_ep=False）。"""

    SPEC = _make_spec(
        key="glm52",
        name="Glm52MoE",
        supports_domino=True,
        supports_sp=False,
        supports_ep=False,
        ep_key="glm52",
    )

    def test_cross_layer_dsa_topk_sharing_eager_domino_ac(self) -> None:
        # 验证 shared 层通过 Glm52StackHooks 复用源层 dsa_topk_ids，且在 eager、Domino 与重入 AC 下均成立
        cfg = _glm52_cfg().model_copy(
            update={"op_cfg": OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch")}
        )
        assert cfg.attention.indexer_types == ["full", "shared", "shared"]
        source_layers = (0, 0, 0)

        def run_with_capture(model: Any, fn: Callable[[Any], Any]) -> tuple[Any, list[tuple[str, int, Any]]]:
            events: list[tuple[str, int, Any]] = []
            handles = []
            for idx in range(len(model.layers)):
                # 钩子注册在 unwrap_checkpoint 后的内层真实 layer 上：重入 AC 的初次前向与反向重算都会触发
                layer = unwrap_checkpoint(model.layers[str(idx)])

                def _pre(mod: Any, args: tuple, kwargs: dict, i: int = idx) -> None:
                    lc = kwargs.get("carry")
                    ctxs = lc if isinstance(lc, list) else [lc]
                    events.append(("in", i, [getattr(c, "dsa_topk_ids", c) for c in ctxs]))

                def _post(mod: Any, args: tuple, out: Any, i: int = idx) -> None:
                    outs = out if isinstance(out, list) else [out]
                    events.append(("out", i, [getattr(o, "next_carry", None) for o in outs]))

                handles.append(layer.register_forward_pre_hook(_pre, with_kwargs=True))
                handles.append(layer.register_forward_hook(_post))
            try:
                out = fn(model)
            finally:
                for h in handles:
                    h.remove()
            _assert_dsa_events_share_source(events, source_layers)
            return out, events

        torch.manual_seed(77)
        model_e: Any = _fill_deterministic(cfg.model_copy(deep=True).build()).to("cpu")
        torch.manual_seed(77)
        model_ac: Any = _fill_deterministic(cfg.model_copy(deep=True).build()).to("cpu")
        model_ac.load_state_dict(copy.deepcopy(model_e.state_dict()))

        def sample_seeded(seed: int, model: Any) -> tuple[SequenceContext, Any]:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                return _text_sample(32)(model)

        s1, l1 = sample_seeded(1001, model_e)
        out_e, _ = run_with_capture(model_e, lambda m: m(s1, l1))  # eager
        loss_e = _scalar_loss(out_e)
        loss_e.backward()

        # Domino 微批（两个不同随机种子的微批输入确保输入不同，共享层在各微批内复用本微批源层 topk）
        s2, l2 = sample_seeded(2002, model_e)
        assert s1.input_ids is not None and s2.input_ids is not None
        assert not torch.equal(s1.input_ids, s2.input_ids), "Domino micro-batches must have distinct inputs"
        run_with_capture(model_e, lambda m: m._micro_batch_forward([s1, s2], [l1, l2]))

        # 重入 AC：先包 CheckpointWrapper 再挂钩子，前向与反向重算各产生一轮共享层捕获，且 loss/梯度对齐 eager
        for k in list(model_ac.layers.keys()):
            model_ac.layers[k] = apply_activation_checkpointing(model_ac.layers[k], preserve_rng_state=True)
        s_ac, l_ac = sample_seeded(1001, model_ac)

        def run_fwd_bwd_ac(m: Any) -> Any:
            loss = _scalar_loss(m(s_ac, l_ac))
            loss.backward()
            return loss

        loss_ac, events_ac = run_with_capture(model_ac, run_fwd_bwd_ac)
        torch.testing.assert_close(loss_ac, loss_e, rtol=1e-4, atol=1e-5)

        source_outs = [vals[0] for kind, i, vals in events_ac if kind == "out" and i == 0]
        assert len(source_outs) >= 2 and all(isinstance(t, torch.Tensor) for t in source_outs)
        for t in source_outs:
            assert torch.equal(t, source_outs[0]), "source dsa_topk_ids drifted between forward and AC recompute"
        for idx in (1, 2):
            shared_ins = [vals[0] for kind, i, vals in events_ac if kind == "in" and i == idx]
            assert len(shared_ins) >= 2, (
                f"shared layer {idx} expected >=2 captures (fwd + bwd recompute), got {len(shared_ins)}"
            )
            for got in shared_ins:
                assert isinstance(got, torch.Tensor) and torch.equal(got, source_outs[0])

        params_e = {clean_checkpoint_fqn(n): p for n, p in model_e.named_parameters() if p.requires_grad}
        params_ac = {clean_checkpoint_fqn(n): p for n, p in model_ac.named_parameters() if p.requires_grad}
        assert set(params_e) == set(params_ac)
        compared = 0
        for name, pe in params_e.items():
            pa = params_ac[name]
            if pe.grad is None and pa.grad is None:
                continue
            assert pe.grad is not None and pa.grad is not None, f"AC grad None mismatch on {name}"
            torch.testing.assert_close(pa.grad, pe.grad, rtol=1e-4, atol=1e-5)
            compared += 1
        assert compared > 0


def _assert_dsa_events_share_source(events: list[tuple[str, int, Any]], source_layers: tuple[int, ...]) -> None:
    last_source_extras: list[Any] | None = None
    shared_checks = 0
    for kind, idx, vals in events:
        if kind == "out" and source_layers[idx] == idx:
            if vals and all(isinstance(v, torch.Tensor) for v in vals):
                last_source_extras = vals
        elif kind == "in" and source_layers[idx] != idx:
            assert last_source_extras is not None and len(vals) == len(last_source_extras)
            for got, src in zip(vals, last_source_extras):
                assert isinstance(got, torch.Tensor) and torch.equal(got, src), (
                    f"shared layer {idx} carry != source layer {source_layers[idx]} dsa_topk_ids"
                )
            shared_checks += 1
    assert shared_checks > 0, "cross-layer dsa_topk_sharing hook observed zero shared-layer checks"


class TestGlm53TextMoEConformance(SyntheticModelConformanceSuite):
    """GLM-5.3 Text（NoPE DSA + mHC）：M1、I2、I3 Domino、I4、I5 编译+EP、I6 与专属契约。"""

    SPEC = _make_spec(
        key="glm53_text",
        name="Glm53TextMoE",
        supports_domino=True,
        supports_sp=False,
        supports_ep=True,
        ep_key="glm53_text",
    )

    def test_hyperconnection_nope_and_shared_mtp_contract(self) -> None:
        # 验证 HyperConnection attn_residual/mlp_residual FP32 参数策略、NoPE rotary_emb=None 及共享 MTP 深度契约
        model = _glm53_text_cfg().build()
        assert model.rotary_emb is None
        assert isinstance(model.layers["1"].attn_residual, HyperConnection)
        assert isinstance(model.layers["1"].mlp_residual, HyperConnection)
        for pname in ("attn_residual.base", "attn_residual.scale", "mlp_residual.base", "mlp_residual.scale"):
            full = f"layers.1.{pname}"
            assert full in model.precision.param_names, f"{full} missing from FP32 persistence policy"
        for name, p in model.named_parameters():
            if name.endswith(("attn_residual.base", "attn_residual.scale", "attn_residual.fn", "mlp_residual.fn")):
                assert p.dtype == torch.float32, f"{name} must be FP32"

        mtp_cfg = _glm53_text_cfg()
        mtp_cfg.mtp_config = MTPConfig(num_layers=2, share_weights=True)
        mtp_model: Any = mtp_cfg.build()
        assert len(mtp_model.mtp_block.layers) == 1 and mtp_model.mtp_block.mtp_config.num_layers == 2
        keys = [
            k
            for n, _ in mtp_model.mtp_block.named_parameters()
            for k in mtp_model.checkpoint_io.to_hf_key_list(f"mtp_block.{n}")
        ]
        assert keys and all("layers.4." in k for k in keys)
        assert mtp_model.checkpoint_io.to_hf_key_list("mtp_block.layers.0.eh_proj.weight")[0].endswith(
            "layers.4.eh_proj.weight"
        )


class TestDeepseekV41MetaDeviceContract:
    """DeepSeek-V4.1 私有路由与文本主干的 Meta 零 CUDA 初始化契约。"""

    def test_deepseek_v41_meta_zero_cuda_subprocess(self) -> None:
        # 验证新子进程（继承 CUDA_VISIBLE_DEVICES 不清卡）下 DeepseekV41Config/DeepseekV41NoAuxRouter meta 构建零 CUDA 初始化
        repo_root = Path(__file__).resolve().parents[2]
        script = r"""
import torch
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.router import DeepseekV41NoAuxRouter, DeepseekV41NoAuxRouterConfig
from xtuner.v1.module.residual import SinglePassHCConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.base import OpBackendConfig

assert not torch.cuda.is_initialized()
with torch.device("meta"):
    v41_router = DeepseekV41NoAuxRouter(
        n_routed_experts=4, num_experts_per_tok=2, router_scaling_factor=1.5,
        scoring_func="sqrtsoftplus", n_group=1, topk_group=1, vision_bias=True,
    )
    assert all(t.is_meta for t in (*v41_router.parameters(), *v41_router.buffers()))
    assert v41_router.e_score_correction_bias_vl.is_meta

    csa2 = CSA2Config(
        num_attention_heads=2, head_dim=8, qk_rope_head_dim=4, q_lora_rank=8, o_lora_rank=8, o_groups=1,
        sliding_window=4, rms_norm_eps=1e-20, rope_theta=10000.0,
        rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING), compress_ratios=[0, 0], compress_rope_theta=160000.0,
        kv_source_layer_ids=[], index_source_layer_ids=[], index_n_heads=2, index_head_dim=8, index_topk=2,
        candidate_source_layer_id=-1, candidate_topk_blocks=2, candidate_block_size=2, sparse_attn_backend="torch",
    )
    v41_cfg = DeepseekV41Config(
        vocab_size=64, max_position_embeddings=64, pad_token_id=0, eos_token_id=1, num_hidden_layers=2,
        hidden_size=16, intermediate_size=16, moe_intermediate_size=16, rms_norm_eps=1e-20, hidden_act="silu", swiglu_limit=10.0,
        attention=csa2, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, hidden_factor=1.0,
        router=DeepseekV41NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sqrtsoftplus", norm_topk_prob=True, router_scaling_factor=1.5, vision_bias=True
        ),
        hc=SinglePassHCConfig(hc_mult=2), engram=None, compile_cfg=False, mtp_config=None, dspark=None,
        op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch", sparse_mla="torch", mhc="torch"),
    )
    model = v41_cfg.build()
assert list(model.parameters()) and all(p.is_meta for p in model.parameters())
assert all(t.is_meta for t in model.state_dict().values())
assert all(not t.is_cuda for t in (*model.parameters(), *model.buffers()))
assert model.rotary_emb.inv_freq.device.type == "cpu"
assert not torch.cuda.is_initialized()
print("DSV41_META_CUDA_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(repo_root),
            env=dict(os.environ, PYTHONPATH=str(repo_root)),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"DeepseekV41 meta subprocess failed:\n{proc.stdout}\n{proc.stderr}"
        assert "DSV41_META_CUDA_OK" in proc.stdout
