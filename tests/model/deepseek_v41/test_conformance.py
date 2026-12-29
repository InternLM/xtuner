"""Tier 2 严格挂载盘 F3 ``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零 SkipTest/pytest.skip）。

- TestDeepSeekV41MountedConformance
  - test_hf_save_load_byte_equal_roundtrip / test_rl_weight_iterator_hf_parity / test_decoder_layer_fwd_bwd_bitwise_parity_with_hf
  - test_domino_micro_batch_loss_and_grad_parity / test_activation_checkpointing_preserves_cross_layer_carry_grads / test_fsdp2_non_dataclass_hygiene
  - test_sequence_parallel_matches_single_rank / test_moe_ep_parity / test_dp2ep_parity / test_torch_compile_matches_eager
  - test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd / test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf / test_dcp_save_load_roundtrip
"""

from __future__ import annotations

import pytest
import torch

from model._mounted_conformance import (
    make_dsv41_vl_twin_builders,
    make_internal_vlm_samples,
)
from xtuner._testing.model_conformance import (
    ModelConformanceSpec,
    ModelConformanceSuite,
    default_dcp_roundtrip_check,
)


_build_model_from_hf, _build_twin = make_dsv41_vl_twin_builders(
    keep_vision=True,
    dtype=torch.bfloat16,
    num_layers=2,
    num_experts=16,
)


_SPEC = ModelConformanceSpec(
    name="DeepSeekV41Mounted",
    family="deepseek_v41",
    hf_checkpoint_env_var="XTUNER_TEST_DEEPSEEK_V41_WEIGHTS",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_vlm_samples(vision_kind="deepseek_v41"),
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
    # DeepseekV41VisionRMSNorm 故意把 weight 钉在 FP32（Exp 3 VL 训练精度），源盘 vision.* 为 BF16：
    # 仅豁免这些 FP32 转换键，M1 仍对它们执行 isfinite + allclose(1e-2)。
    m1_source_conversion_exempt_keys=frozenset(
        [f"vision.blocks.{i}.{norm}.weight" for i in range(32) for norm in ("norm1", "norm2")] + ["vision.norm.weight"]
    ),
)


@pytest.mark.mounted_conformance
class TestDeepSeekV41MountedConformance(ModelConformanceSuite):
    """deepseek_v41 挂载盘严格 F3 门禁（环境变量 ``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS``，全部 13 个继承门禁零跳过执行）。

    M2 在 FP32 校准容差下全量对齐、零 waiver，M3 及其余门禁全部真实执行。
    """

    SPEC = _SPEC
