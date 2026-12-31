"""Tier 2 严格挂载盘 F3
``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零
SkipTest/pytest.skip）。

- TestQwen3VLMountedConformance（QWEN3_VL_DENSE_PATH）
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
- TestQwen3VLMoEMountedConformance（QWEN3_VL_MOE_PATH）
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
"""

from __future__ import annotations

import pytest
import torch
from model._mounted_conformance import (
    PatchGridMediaBuilder,
    configure_eager_backends,
    make_internal_vlm_samples,
    make_vlm_twin_builders,
)

from transformers import Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration
from xtuner._testing.model_conformance import ModelConformanceSpec, ModelConformanceSuite
from xtuner.v1.data_proto import DeepStackExtra
from xtuner.v1.model.qwen3_vl import Qwen3VLBaseConfig


_QWEN3_VL_MEDIA_BUILDER = PatchGridMediaBuilder(use_mrope=True)


def _build_qwen3_vl_hygiene_samples() -> tuple[DeepStackExtra, ...]:
    return (
        DeepStackExtra(
            visual_embeds=[torch.zeros(1, 8)],
            visual_pos_masks=torch.tensor([[False, True, False]]),
        ),
    )


_build_model_from_hf, _build_twin = make_vlm_twin_builders(
    cfg_cls=Qwen3VLBaseConfig,
    hf_cls=Qwen3VLForConditionalGeneration,
    sample_builder=_QWEN3_VL_MEDIA_BUILDER,
    dtype=torch.bfloat16,
    num_layers=4,
    cfg_mutator=configure_eager_backends,
)


_SPEC = ModelConformanceSpec(
    name="Qwen3VLMounted",
    hf_checkpoint_env_var="QWEN3_VL_DENSE_PATH",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_vlm_samples(sample_builder=_QWEN3_VL_MEDIA_BUILDER),
    build_extra_hygiene_samples=_build_qwen3_vl_hygiene_samples,
    save_dtype=torch.bfloat16,
    supports_rl_weight_sync=True,
    supports_sp=True,
    supports_ep=False,
    supports_dp2ep=False,
    supports_domino=False,
    supports_compile=True,
    supports_ac_carry=True,
)


@pytest.mark.mounted_conformance
class TestQwen3VLMountedConformance(ModelConformanceSuite):
    """qwen3_vl Dense 挂载盘严格 F3 门禁（环境变量 ``QWEN3_VL_DENSE_PATH``，全部 13
    个继承门禁零跳过执行）。"""

    SPEC = _SPEC


_build_moe_model_from_hf, _build_moe_twin = make_vlm_twin_builders(
    cfg_cls=Qwen3VLBaseConfig,
    hf_cls=Qwen3VLMoeForConditionalGeneration,
    sample_builder=_QWEN3_VL_MEDIA_BUILDER,
    dtype=torch.bfloat16,
    num_layers=4,
    num_experts=16,
    cfg_mutator=configure_eager_backends,
)


@pytest.mark.mounted_conformance
class TestQwen3VLMoEMountedConformance(ModelConformanceSuite):
    """qwen3_vl MoE 挂载盘严格 F3 门禁（环境变量 ``QWEN3_VL_MOE_PATH``，全部 13
    个继承门禁零跳过执行）。"""

    SPEC = ModelConformanceSpec(
        name="Qwen3VLMoEMounted",
        hf_checkpoint_env_var="QWEN3_VL_MOE_PATH",
        build_model_from_hf=_build_moe_model_from_hf,
        build_reduced_hf_twin=_build_moe_twin,
        build_sample_inputs=make_internal_vlm_samples(sample_builder=_QWEN3_VL_MEDIA_BUILDER),
        build_extra_hygiene_samples=_build_qwen3_vl_hygiene_samples,
        save_dtype=torch.bfloat16,
        supports_rl_weight_sync=True,
        supports_sp=True,
        supports_ep=True,
        supports_dp2ep=True,
        supports_domino=True,
        supports_compile=True,
        supports_ac_carry=True,
    )
