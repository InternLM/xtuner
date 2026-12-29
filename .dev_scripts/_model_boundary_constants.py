"""Static constants and allowlists for the Stage 2 model boundary checker."""

import re


_PACKAGE_RANKS = {
    "ops_core": 1,
    "ops": 2,
    "module_core": 3,
    "module": 4,
    "model_core": 5,
    "model_hf": 6,
    "model": 7,
}
_D11_SOURCE_PACKAGES = frozenset({"loss", "data_proto"})
_D11_MODEL_PACKAGES = ("model", "model_core", "model_hf")

_OPTIONAL_OP_DEPS = frozenset(
    {
        "flash_attn",
        "flash_attn_interface",
        "flash_mla",
        "triton",
        "cutlass",
        "cuda",
        "cudnn",
        "fla",
        "causal_conv1d",
        "causal_conv1d_cuda",
        "grouped_gemm",
        "deep_gemm",
        "deep_ep",
        "deep_ep_cpp",
        "deep_select",
        "tilelang",
        "lmdeploy",
        "torch_npu",
        "mindspeed",
        "liger_kernel",
        "transformer_engine",
        "apex",
        "xformers",
        "sgl_kernel",
    }
)
_L1_OP_FAMILIES = ("attn", "rms_norm", "rotary_emb", "act_fn", "moe", "causal_conv1d", "quant", "sparse_mla")

_SINGLE_MODEL_TOKENS = (
    "deepseek",
    "dsv4",
    "qwen",
    "chatglm",
    "glm",
    "gpt_oss",
    "gptoss",
    "kimi",
    "minimax",
    "ernie",
    "llama",
    "intern",
    "mistral",
    "gemma",
    "baichuan",
    "stepfun",
    "v41_",
    "kpool",
)
_LEGACY_OPS_FILE_ALLOWLIST: frozenset[str] = frozenset()

_DELETED_LEGACY_SYMBOLS = frozenset(
    {
        "DenseDecoderLayer",
        "MoEDecoderLayer",
        "Glm53DenseDecoderLayer",
        "Glm53MoEDecoderLayer",
        "GLM52DenseDecoderLayer",
        "GLM52MoEDecoderLayer",
        "GLM52MTPLayer",
        "GLM52MTPBlock",
        "PreMoEOutput",
    }
)
_FORBIDDEN_SC_FIELDS = frozenset(
    {
        "token_types",
        "raw_token_types",
        "_raw_token_types",
        "token_type_ids",
        "raw_token_type_ids",
        "token_type_field_names",
        "v41_image_markers",
        "deepseek_v41_token_types",
        "deepstack_visual_embeds",
        "visual_pos_masks",
    }
)
_R9_PACKAGES = ("ops_core", "module_core", "model_core", "model_hf")
_CORE_EXTERNAL_ISOLATION_PACKAGES = ("ops_core", "module_core", "model_core")
_HF_FORBIDDEN_IMPORT_ROOTS = frozenset({"transformers", "safetensors", "huggingface_hub"})
_FORBIDDEN_CORE_HF_ATTRS = frozenset(
    {
        "hf_weight_adapter",
        "_hf_path",
        "_weight_dequantizer",
        "raw_hf_config",
        "load_spec_mapping",
    }
)
_INIT_PACKAGES = ("ops_core", "ops", "module_core", "module", "model_core", "model_hf", "model")
_FROZEN_MODEL_EXPORTS = frozenset(
    {
        "BaseModel",
        "TransformerConfig",
        "get_model_config",
        "get_model_config_from_hf",
        "MoE",
        "MoEConfig",
        "MoEModelOutputs",
        "BalancingLossConfig",
        "ZLossConfig",
        "GreedyRouterConfig",
        "Dense",
        "TorchCompileOption",
        "DEFAULT_FLOAT8_CFG",
        "XTunerBaseModelConfig",
        "DeepSeekV3Config",
        "DeepseekV41BaseConfig",
        "DeepseekV41Config",
        "DeepseekV41DSparkConfig",
        "DeepseekV41MTPConfig",
        "Glm52MoEConfig",
        "Glm53TextMoEConfig",
        "GptOss21BA3P6Config",
        "GptOss117BA5P8Config",
        "GptOssConfig",
        "InternS1BaseConfig",
        "InternS1Config",
        "InternS1MiniConfig",
        "InternVL3P5Dense1BConfig",
        "InternVL3P5Dense8BConfig",
        "InternVL3P5MoE30BA3Config",
        "InternVLBaseConfig",
        "Qwen2Dense7BConfig",
        "Qwen2DenseConfig",
        "Qwen3Dense0P6BConfig",
        "Qwen3Dense4BConfig",
        "Qwen3Dense8BConfig",
        "Qwen3DenseConfig",
        "Qwen3MoE30BA3Config",
        "Qwen3MoEConfig",
        "Qwen3MoEFoPEConfig",
        "Qwen3_5_VLDense4BConfig",
        "Qwen3_5_VLMoE35BA3Config",
        "Qwen3VLDense2BConfig",
        "Qwen3VLDense4BConfig",
        "Qwen3VLDense8BConfig",
        "Qwen3VLMoE30BA3Config",
        "Qwen3VLMoE235BA22Config",
    }
)
_STRING_REF_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?")

_R14_CORE_FILES = (
    "xtuner/_testing/model_conformance.py",
    "xtuner/_testing/synthetic_conformance.py",
    "xtuner/_testing/op_conformance.py",
    "tests/model/_mounted_conformance.py",
)
_UNWAIVABLE_GATES = frozenset({"M1", "DCP", "FSDP2_HYGIENE"})
# Human-approved minimal objective waiver set (CI fails on any unregistered waiver).
APPROVED_D_WAIVERS: dict[str, frozenset[str]] = {
    "deepseek_v3": frozenset({"M2"}),
}
# 人工审批的 M2 豁免紧误差上界 (atol, rtol)；必须与 xtuner/_testing/model_conformance.py 保持一致。
APPROVED_M2_BOUNDS: dict[str, tuple[float, float]] = {
    "deepseek_v3": (5e-4, 5e-4),
}
_MOE_MODEL_FAMILIES = frozenset({"deepseek_v3", "deepseek_v41", "glm52", "glm53", "gpt_oss", "qwen3", "qwen3_5"})
_MIXED_DENSE_MOE_FAMILIES = frozenset({"qwen3"})
_R15_COMPAT_EXEMPT_FILES = frozenset(
    {
        "tests/model_hf/test_model_init_and_handoff.py",
        "tests/model_core/test_base_and_purity.py",
        "tests/ops_core/test_ops_core_contracts.py",
    }
)
_R15_TEST_DIRS = (
    "tests/ops_core",
    "tests/ops",
    "tests/module_core",
    "tests/module",
    "tests/model_core",
    "tests/model_hf",
    "tests/model",
)
_README_BUDGETS = (
    ("xtuner/v1/ops_core/README.md", 60, 3600),
    ("xtuner/v1/ops/README.md", 60, 3600),
    ("xtuner/v1/module_core/README.md", 60, 3600),
    ("xtuner/v1/module/README.md", 60, 3600),
    ("xtuner/v1/model_core/README.md", 60, 3600),
    ("xtuner/v1/model_hf/README.md", 60, 3600),
    ("xtuner/v1/model/README.md", 60, 3600),
    ("xtuner/v1/model/deepseek_v41/README.md", 60, 3600),
)
# Frozen external compatibility shims retained by D3 (only these 7 model/ shim files may remain).
_FROZEN_MODEL_SHIM_FILES = frozenset(
    {
        "xtuner/v1/model/__init__.py",
        "xtuner/v1/model/base.py",
        "xtuner/v1/model/moe/qwen3.py",
        "xtuner/v1/model/moe/gpt_oss.py",
        "xtuner/v1/model/compose/glm53/__init__.py",
        "xtuner/v1/model/compose/qwen3_vl/__init__.py",
        "xtuner/v1/model/compose/deepseek_v41/__init__.py",
    }
)
_NEW_MODEL_DIFF_CORE_PREFIXES = (
    "xtuner/v1/ops_core/",
    "xtuner/v1/module_core/",
    "xtuner/v1/model_core/",
    "xtuner/v1/model_hf/",
    "xtuner/_testing/",
    "tests/ops_core/",
    "tests/module_core/",
    "tests/model_core/",
    "tests/model_hf/",
    ".dev_scripts/check_model_boundaries.py",
    ".dev_scripts/_model_boundary_",
    "tests/model/_mounted_conformance.py",
    "xtuner/v1/model/__init__.py",
)
_NEW_MODEL_DIFF_ALLOWED_CORE_FILES: frozenset[str] = frozenset()

_LEGACY_SHIM_PKG_PREFIXES = (
    "xtuner.v1.model.dense",
    "xtuner.v1.model.moe",
    "xtuner.v1.model.compose",
    "xtuner.v1.module.linear",
    "xtuner.v1.module.grouped_linear",
    "xtuner.v1.module.rms_norm",
    "xtuner.v1.module.dispatcher",
    "xtuner.v1.module.decoder_layer",
    "xtuner.v1.ops.comm",
    "xtuner.v1.ops.tensor_parallel",
)
_LEGACY_SHIM_MODEL_MODULES = (
    "base",
    "utils",
)
