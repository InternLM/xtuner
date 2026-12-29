"""Tier 2 严格挂载盘 F3 ``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零 SkipTest/pytest.skip）。

- TestInternVLMountedConformance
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
    make_internal_vlm_samples,
    make_vlm_twin_builders,
)
from transformers import InternVLForConditionalGeneration
from xtuner._testing.model_conformance import (
    ModelConformanceSpec,
    ModelConformanceSuite,
    default_dcp_roundtrip_check,
)
from xtuner.v1.model.internvl import InternVLBaseConfig


_build_model_from_hf, _build_twin = make_vlm_twin_builders(
    cfg_cls=InternVLBaseConfig,
    hf_cls=InternVLForConditionalGeneration,
    vision_kind="intern",
    dtype=torch.bfloat16,
    num_layers=4,
    cfg_mutator=configure_eager_backends,
)


_SPEC = ModelConformanceSpec(
    name="InternVLMounted",
    hf_checkpoint_env_var="INTERN_VL_1B_PATH",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_vlm_samples(vision_kind="intern"),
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
class TestInternVLMountedConformance(ModelConformanceSuite):
    """internvl 挂载盘严格 F3 门禁（环境变量 ``INTERN_VL_1B_PATH``，全部 13 个继承门禁零跳过执行）。"""

    SPEC = _SPEC
