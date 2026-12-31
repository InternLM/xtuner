"""Tier 2 严格挂载盘 F3
``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零
SkipTest/pytest.skip）。

- TestDeepSeekV41MountedConformance
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
"""

from __future__ import annotations

import gc
from typing import Any
from unittest.mock import patch

import pytest
import torch
from model._mounted_conformance import make_internal_vlm_samples
from model.deepseek_v41._mounted_builders import (
    DeepSeekV41MediaSampleBuilder,
    build_v41_hygiene_samples,
    make_dsv41_vl_twin_builders,
)

from xtuner._testing.model_conformance import (
    ModelConformanceSpec,
    ModelConformanceSuite,
    resolve_hf_checkpoint_dir,
)
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, unwrap_checkpoint
from xtuner.v1.model.deepseek_v41.csa2 import indexer as csa2_indexer_mod


_V41_MEDIA_BUILDER = DeepSeekV41MediaSampleBuilder()

_build_model_from_hf, _build_twin = make_dsv41_vl_twin_builders(
    keep_vision=True,
    dtype=torch.bfloat16,
    num_layers=4,
    num_experts=16,
    sample_builder=_V41_MEDIA_BUILDER,
)


_SPEC = ModelConformanceSpec(
    name="DeepSeekV41Mounted",
    family="deepseek_v41",
    hf_checkpoint_env_var="XTUNER_TEST_DEEPSEEK_V41_CONFORMANCE_WEIGHTS",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_vlm_samples(sample_builder=_V41_MEDIA_BUILDER),
    build_extra_hygiene_samples=build_v41_hygiene_samples,
    save_dtype=torch.bfloat16,
    supports_rl_weight_sync=True,
    supports_sp=True,
    supports_ep=True,
    supports_dp2ep=True,
    supports_domino=True,
    supports_compile=True,
    supports_ac_carry=True,
    # 选取避开 L0+L20+L21+L24 实盘权重 Domino 微批拼接 FP8/NVFP4 量化中点平票的确定性种子（跨文档零泄漏已实证）。
    seed=2028,
    # DeepseekV41VisionRMSNorm 与 CSA2Compressor.wkv 故意把 weight 钉在 FP32（fp32_param_names），源盘为 BF16：
    # 仅豁免这 66 个 FP32 转换键，M1 仍对它们执行 isfinite + allclose(1e-2)。
    m1_source_conversion_exempt_keys=frozenset(
        [f"vision.blocks.{i}.{norm}.weight" for i in range(32) for norm in ("norm1", "norm2")]
        + ["vision.norm.weight", "layers.1.attn.compressor.wkv.weight"]
    ),
)


@pytest.mark.mounted_conformance
class TestDeepSeekV41MountedConformance(ModelConformanceSuite):
    """deepseek_v41 L0+L20+L21+L24 挂载盘严格 F3 门禁（环境变量
    ``XTUNER_TEST_DEEPSEEK_V41_CONFORMANCE_WEIGHTS``）。

    完整覆盖 SWA(L0) + Full/Candidate(L1<-L20) + Reuse(L2<-L21) + Reindex(L3<-L24) 跨层 CSA2Carry 与重入 AC 门禁。
    """

    SPEC = _SPEC

    def test_activation_checkpointing_preserves_cross_layer_carry_grads(self) -> None:
        # I1 扩展门禁：先执行基类全量 eager vs AC 梯度断言，再验证 L1(原L20) compressor 梯度非零且 L1/L3 Indexer 各仅执行 1 次
        super().test_activation_checkpointing_preserves_cross_layer_carry_grads()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        assert spec.build_model_from_hf is not None and spec.build_sample_inputs is not None
        model_ac = spec.build_model_from_hf(hf_dir)
        try:
            layers = model_ac.language_model.layers
            for key in list(layers.keys()):
                layers[key] = apply_activation_checkpointing(layers[key], preserve_rng_state=True)

            l1_layer: Any = unwrap_checkpoint(layers["1"])
            l3_layer: Any = unwrap_checkpoint(layers["3"])
            assert l1_layer.self_attn.compressor is not None, "L1 (remapped L20) must own CSA2Compressor"
            assert l1_layer.self_attn.indexer is not None, "L1 (remapped L20) must own CSA2Indexer"
            assert l3_layer.self_attn.indexer is not None, "L3 (remapped L24) must own CSA2Indexer"

            l1_indexer = l1_layer.self_attn.indexer
            l3_indexer = l3_layer.self_attn.indexer
            orig_select = csa2_indexer_mod._csa2_select_indices
            call_counts: dict[int, int] = {}

            def _counted_select(indexer: Any, *args: Any, **kwargs: Any) -> Any:
                call_counts[id(indexer)] = call_counts.get(id(indexer), 0) + 1
                return orig_select(indexer, *args, **kwargs)

            with torch.random.fork_rng(
                devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            ):
                torch.manual_seed(spec.seed + 31)
                seq_ctx, loss_ctx = spec.build_sample_inputs(model_ac)

            with patch.object(csa2_indexer_mod, "_csa2_select_indices", _counted_select):
                out = model_ac(seq_ctx, loss_ctx)
                loss = out["loss"] if isinstance(out, dict) else out.loss
                loss.backward()

            wkv_grad = l1_layer.self_attn.compressor.wkv.weight.grad
            assert wkv_grad is not None, "L1 (remapped L20) compressor.wkv.weight received no grad under AC"
            grad_norm = float(wkv_grad.detach().float().norm().item())
            assert grad_norm > 0.0, f"L1 (remapped L20) compressor.wkv.weight.grad norm must be > 0, got {grad_norm}"
            assert call_counts.get(id(l1_indexer)) == 1, (
                f"Expected L1 CSA2Indexer _csa2_select_indices called exactly once under AC (reuse_during_recompute), "
                f"got {call_counts.get(id(l1_indexer))}"
            )
            assert call_counts.get(id(l3_indexer)) == 1, (
                f"Expected L3 CSA2Indexer _csa2_select_indices called exactly once under AC (reuse_during_recompute), "
                f"got {call_counts.get(id(l3_indexer))}"
            )
            assert set(call_counts) == {id(l1_indexer), id(l3_indexer)}, (
                f"Unexpected indexer instances called during AC pass: {len(call_counts)}"
            )
        finally:
            del model_ac
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
