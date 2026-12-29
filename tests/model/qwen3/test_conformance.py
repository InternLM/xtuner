"""Tier 2 严格挂载盘 F3 ``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零 SkipTest/pytest.skip）。

- TestQwen3MountedConformance（QWEN3_PATH）
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
- TestQwen3MoEMountedConformance（QWEN3_MOE_PATH）
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
"""

from __future__ import annotations

import pytest
import torch

from model._mounted_conformance import (
    configure_eager_backends,
    make_internal_text_samples,
    make_text_twin_builders,
)
from transformers import Qwen3ForCausalLM, Qwen3MoeForCausalLM
from xtuner._testing.model_conformance import (
    ModelConformanceSpec,
    ModelConformanceSuite,
    default_dcp_roundtrip_check,
)
from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoEConfig


_build_model_from_hf, _build_twin = make_text_twin_builders(
    cfg_cls=Qwen3DenseConfig,
    hf_cls=Qwen3ForCausalLM,
    dtype=torch.bfloat16,
    num_layers=4,
    cfg_mutator=configure_eager_backends,
)


_SPEC = ModelConformanceSpec(
    name="Qwen3Mounted",
    hf_checkpoint_env_var="QWEN3_PATH",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_text_samples(),
    save_dtype=torch.bfloat16,
    supports_rl_weight_sync=True,
    supports_sp=True,
    supports_ep=False,
    supports_dp2ep=False,
    supports_domino=False,
    supports_compile=True,
    supports_ac_carry=True,
    supports_hf_roundtrip=True,
    supports_dcp_roundtrip=True,
    dcp_check_fn=default_dcp_roundtrip_check,
)


@pytest.mark.mounted_conformance
class TestQwen3MountedConformance(ModelConformanceSuite):
    """qwen3 挂载盘严格 F3 门禁（环境变量 ``QWEN3_PATH``，全部 13 个继承门禁零跳过执行）。"""

    SPEC = _SPEC


# M2 用 CPU FP32 消除 BF16 router top-k 平分翻转而严格满足 1e-5；M3 生产 FSDP2 BF16 门禁保留 GPU BF16 + FA2。
_build_moe_model_from_hf, _build_moe_twin = make_text_twin_builders(
    cfg_cls=Qwen3MoEConfig,
    hf_cls=Qwen3MoeForCausalLM,
    dtype=torch.bfloat16,
    num_layers=4,
    num_experts=16,
    cfg_mutator=configure_eager_backends,
)


@pytest.mark.mounted_conformance
class TestQwen3MoEMountedConformance(ModelConformanceSuite):
    """Qwen3-MoE 挂载盘严格 F3 门禁（环境变量 QWEN3_MOE_PATH，继承全部 13 个门禁方法，零跳过）。"""

    SPEC = ModelConformanceSpec(
        name="Qwen3MoEMounted",
        hf_checkpoint_env_var="QWEN3_MOE_PATH",
        build_model_from_hf=_build_moe_model_from_hf,
        build_reduced_hf_twin=_build_moe_twin,
        build_sample_inputs=make_internal_text_samples(),
        save_dtype=torch.bfloat16,
        supports_rl_weight_sync=True,
        supports_sp=True,
        supports_ep=True,
        supports_dp2ep=True,
        supports_domino=True,
        supports_compile=True,
        supports_ac_carry=True,
        supports_hf_roundtrip=True,
        supports_dcp_roundtrip=True,
        dcp_check_fn=default_dcp_roundtrip_check,
    )
