"""Tier 2 严格挂载盘 F3 ``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零 SkipTest/pytest.skip）。

- TestGlm52MountedConformance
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

from transformers import GlmMoeDsaForCausalLM
from xtuner._testing.model_conformance import ModelConformanceSpec, ModelConformanceSuite
from xtuner.v1.model.glm52 import Glm52MoEConfig
from xtuner.v1.model.glm52.glm52 import Glm52DSACarry


def _build_glm52_hygiene_samples() -> tuple[Glm52DSACarry, ...]:
    return (Glm52DSACarry(dsa_topk_ids=torch.zeros(1, 4, 2, dtype=torch.long)),)


_build_model_from_hf, _build_twin = make_text_twin_builders(
    cfg_cls=Glm52MoEConfig,
    hf_cls=GlmMoeDsaForCausalLM,
    dtype=torch.bfloat16,
    num_layers=4,
    num_experts=32,
    cfg_mutator=configure_eager_backends,
    seq_lens=(64, 64),
)


_SPEC = ModelConformanceSpec(
    name="Glm52Mounted",
    hf_checkpoint_env_var="GLM5_2_TINY_MOE_PATH",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_text_samples(),
    build_extra_hygiene_samples=_build_glm52_hygiene_samples,
    save_dtype=torch.bfloat16,
    supports_rl_weight_sync=True,
    supports_sp=True,
    supports_ep=True,
    supports_dp2ep=True,
    supports_domino=True,
    supports_compile=True,
    supports_ac_carry=True,
)


@pytest.mark.mounted_conformance
class TestGlm52MountedConformance(ModelConformanceSuite):
    """glm52 挂载盘严格 F3 门禁（环境变量 ``GLM5_2_TINY_MOE_PATH``，全部 13 个继承门禁零跳过执行）。"""

    SPEC = _SPEC
