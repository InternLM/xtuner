"""Tier 2 严格挂载盘 F3 ``ModelConformanceSuite``（``@pytest.mark.mounted_conformance``，零 SkipTest/pytest.skip）。

- TestGlm53MountedConformance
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

from transformers import Glm5NextForConditionalGeneration
from xtuner._testing.model_conformance import ModelConformanceSpec, ModelConformanceSuite
from xtuner.v1.model.glm53 import Glm53BaseConfig
from xtuner.v1.module.residual.hyper_connection import _HCState


# 平滑低频图像块避免 i.i.d. 白噪声产生尖刺视觉特征；strict=True 默认核验零 missing/unloaded 与目录级键双射。
_GLM53_MEDIA_BUILDER = PatchGridMediaBuilder(
    attach_mm_token_type_ids=True,
    smooth_pixels=True,
    pixel_std=0.4,
)


def _build_glm53_hygiene_samples() -> tuple[_HCState, ...]:
    return (
        _HCState(
            streams=torch.zeros(1, 4, 4, 8),
            post=torch.ones(1, 4, 4),
            comb=torch.eye(4).view(1, 1, 4, 4).expand(1, 4, 4, 4).clone(),
        ),
    )


_build_model_from_hf, _build_twin = make_vlm_twin_builders(
    cfg_cls=Glm53BaseConfig,
    hf_cls=Glm5NextForConditionalGeneration,
    sample_builder=_GLM53_MEDIA_BUILDER,
    dtype=torch.bfloat16,
    num_layers=4,
    num_experts=32,
    cfg_mutator=configure_eager_backends,
    m3_hf_attn_impl="sdpa",
    twin_device="cuda:0",
)


_SPEC = ModelConformanceSpec(
    name="Glm53Mounted",
    hf_checkpoint_env_var="GLM_5_3_FLASH_PATH",
    build_model_from_hf=_build_model_from_hf,
    build_reduced_hf_twin=_build_twin,
    build_sample_inputs=make_internal_vlm_samples(sample_builder=_GLM53_MEDIA_BUILDER),
    build_extra_hygiene_samples=_build_glm53_hygiene_samples,
    save_dtype=torch.bfloat16,
    supports_rl_weight_sync=True,
    supports_sp=True,
    supports_ep=True,
    supports_dp2ep=True,
    supports_domino=True,
    supports_compile=True,
    supports_ac_carry=True,
    key_grad_probe_names=(
        ("language_model.layers.0.mlp.down_proj.weight", "model.language_model.layers.0.mlp.down_proj.weight"),
        ("language_model.layers.0.self_attn.k_proj.weight", "model.language_model.layers.0.self_attn.k_proj.weight"),
        ("language_model.layers.0.self_attn.o_proj.weight", "model.language_model.layers.0.self_attn.o_proj.weight"),
        ("language_model.layers.0.self_attn.q_proj.weight", "model.language_model.layers.0.self_attn.q_proj.weight"),
        ("language_model.layers.1.self_attn.o_proj.weight", "model.language_model.layers.1.self_attn.o_proj.weight"),
        ("language_model.layers.3.self_attn.o_proj.weight", "model.language_model.layers.3.self_attn.o_proj.weight"),
    ),
)


@pytest.mark.mounted_conformance
class TestGlm53MountedConformance(ModelConformanceSuite):
    """glm53 挂载盘严格 F3 门禁（环境变量 ``GLM_5_3_FLASH_PATH``，全部 13 个继承门禁零跳过执行）。

    M2 原生未修改 HF FP32 1e-5 对齐、M3 生产路径与其余门禁全部真实执行（零 waiver）。
    """

    SPEC = _SPEC
