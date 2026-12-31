"""Static constants and allowlists for the Stage 2 model boundary checker."""

import re


_OPS_RANK1_DIRS = frozenset({"comm", "tensor_parallel"})
_OPS_RANK1_FILES = frozenset({"base.py"})
_MODULE_RANK3_DIRS = frozenset({"linear", "grouped_linear", "rms_norm", "head", "dispatcher", "decoder_layer"})
_MODULE_RANK3_FILES = frozenset({"rope/protocol.py"})
_MODULE_RANK4_DIRS = frozenset({"attention", "router", "residual", "mtp", "rope"})
_MODEL_NON_FAMILY_DIRS = frozenset({"core", "hf", "dense", "moe", "compose", "utils"})
_MODEL_NON_SHIM_ROOT_FILES = frozenset({"__init__.py", "registry.py"})
_DELETED_LEGACY_TOP_PACKAGES = frozenset({"ops_core", "module_core", "model_core", "model_hf", "model_registry"})
_D11_SOURCE_PACKAGES = frozenset({"loss", "data_proto"})
_D11_MODEL_PACKAGES = ("model", "model_core", "model_hf")

_OPTIONAL_OP_DEPS = frozenset(
    {
        "adaptive_gemm",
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
_L1_OP_FAMILIES = (
    "attn",
    "rms_norm",
    "rotary_emb",
    "act_fn",
    "moe",
    "causal_conv1d",
    "quant",
    "sparse_mla",
    "kda",
    "gated_deltanet",
)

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
        "PreMLPStep",
        "forward_domino_moe_layer",
        "prepare_single_input",
        "build_layer_ctx",
        "FSDPTopology",
        "CompileResolver",
        "DraftHeadProtocol",
        "shard_vision_tower",
        "_before_fsdp_shard",
        "_fsdp_ignored_params",
        "_init_load_spec",
    }
)
# CORE-DEEP-1 动态扫描 xtuner/v1/model/core/*.py，仅排除公开门面/主干/组合/类型入口文件。
_CORE_DEEP1_EXCLUDED_FILES = frozenset({"__init__.py", "base.py", "backbone.py", "compose.py", "types.py"})
_CORE_DEEP1_FORBIDDEN_OWNER_ATTRS = frozenset({"_model", "model", "_owner"})
_CORE_DEEP1_FORBIDDEN_PRIVATE_HOOKS = frozenset({"_before_fsdp_shard", "_fsdp_ignored_params", "_init_load_spec"})
_CORE_DEEP1_BASEMODEL_PATHS = ("xtuner/v1/model/core/base.py",)
_CORE_DEEP1_FORBIDDEN_BASEMODEL_HF_PROXIES = frozenset(
    {
        "to_hf_key_list",
        "_model_hf_keys",
        "hf_tensor_to_canonical",
        "param_to_safetensor",
        "_get_hf_param",
        "_read_hf_tensor",
        "_read_hf_tensors",
        "_collect_full_state_dict",
        "load_spec_mapping",
        "hf_weight_adapter",
        "_hf_path",
        "_init_load_spec",
        "weight_dequantizer",
    }
)
_CORE_DEEP2_MOE_FFN_PATHS = ("xtuner/v1/module/decoder_layer/moe_ffn.py",)
_CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS = frozenset(
    {
        "PreMLPStep",
        "forward_domino_moe_layer",
        "before_mlp",
        "after_mlp",
        "prepare_single_input",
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
_R9_ALLOWED_RANKS = frozenset({1, 2, 3, 4, 5, 6})
# 共享算法类名（非单模型私有符号），仅允许在 xtuner.v1.module 命名空间内导入。
_R9_ALLOWED_SHARED_SYMBOLS = frozenset({"KimiDeltaAttention"})
# 第三方算法 kernel 库自身的命名空间（cuDNN DSA 算法包），非模型家族导入。
_R9_ALLOWED_EXTERNAL_IMPORT_PREFIXES = frozenset({"cudnn.deepseek_sparse_attention"})
# 共享 RoPE 算法枚举字面量精确豁免（文件路径, 字符串字面量），不做全局放宽。
_R9_ALLOWED_STRING_LITERAL_EXEMPTIONS = frozenset({("xtuner/v1/module/rope/rope.py", "llama3")})
# D15 外部兼容纯 re-export 测试垫片白名单（路径 -> 允许的唯一目标模块前缀；必须通过结构+目标双校验）。
_D15_TESTING_SHIMS: dict[str, str] = {
    "xtuner/_testing/deepseek_v41_torch_moe.py": "tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe",
}
_R11_PURE_RANKS = frozenset({1, 2, 3, 4, 5})
_HF_FORBIDDEN_IMPORT_ROOTS = frozenset({"transformers", "safetensors", "huggingface_hub"})
_FORBIDDEN_CORE_HF_ATTRS = frozenset(
    {
        "hf_weight_adapter",
        "_hf_path",
        "_weight_dequantizer",
        "weight_dequantizer",
        "raw_hf_config",
        "load_spec_mapping",
    }
)
_INIT_PACKAGES = ("ops", "module", "model")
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
    "xtuner/_testing/_conformance_numerics.py",
    "xtuner/_testing/_conformance_dist_workers.py",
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
# 人工审批的 M1 源盘 dtype 转换豁免键（65 个 FP32 视觉 norm 键 + 1 个 CSA2Compressor.wkv FP32 键 = 66 键）；
# 必须与 xtuner/_testing/model_conformance.py 逐键一致。
APPROVED_M1_EXEMPT_KEYS: dict[str, frozenset[str]] = {
    "deepseek_v41": frozenset(
        [f"vision.blocks.{i}.{norm}.weight" for i in range(32) for norm in ("norm1", "norm2")]
        + ["vision.norm.weight", "layers.1.attn.compressor.wkv.weight"]
    ),
}
# 默认算子一致性容差基线；必须与 xtuner/_testing/op_conformance.py 保持一致。
DEFAULT_OP_TOLERANCE_BOUNDS: dict[str, float] = {
    "hf_atol": 0.0,
    "hf_rtol": 0.0,
    "fp64_rel_l2_tol": 2e-2,
    "oracle_atol": 1e-2,
    "oracle_rtol": 1e-2,
    "fp32_atol": 1e-5,
}
# 人工审批的非默认放宽算子容差上界（共 15 项）；必须与 xtuner/_testing/op_conformance.py 逐键一致。
APPROVED_OP_TOLERANCE_BOUNDS: dict[str, dict[str, float]] = {
    "triton_clamped_swiglu_fp32_cuda": {"fp32_atol": 1e-4},
    "flash_v2_cuda": {"oracle_atol": 2e-2, "oracle_rtol": 2e-2},
    "flash_v3_cuda": {"oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "gpt_oss_flash_sink_gpu": {"oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "fla_causal_conv1d_k7_gpu": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "dao_causal_conv1d_k4_gpu": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "cuda_grouped_gemm_permute": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 2e-2, "oracle_rtol": 2e-2},
    "adaptive_gemm_fp8_group_gemm_cuda": {"fp64_rel_l2_tol": 6e-2, "oracle_atol": 5e-2, "oracle_rtol": 5e-2},
    "torch_rms_norm_cpu": {"hf_atol": 1e-2, "hf_rtol": 1e-2},
    "triton_rms_norm_cuda": {
        "hf_atol": 1e-2,
        "hf_rtol": 1e-2,
        "oracle_atol": 2e-2,
        "oracle_rtol": 2e-2,
        "fp32_atol": 1e-4,
    },
    "flash_mla_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "tilelang_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "cudnn_dsa_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "flash_mla_cudnn_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "flash_mla_cudnn_sparse_mla_sink_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
}
# 禁止写区 conformance spec 传入的逃生口参数（已从 Spec 契约删除，AST 棘轮双保险封禁）。
FORBIDDEN_SPEC_ESCAPE_KWARGS = frozenset(
    {
        "m2_check_fn",
        "m3_check_fn",
        "dcp_check_fn",
        "supports_hf_roundtrip",
        "supports_dcp_roundtrip",
    }
)
FORBIDDEN_OP_SPEC_ESCAPE_KWARGS = frozenset({"is_available_fn"})
# D-W4-2 方案 A：仅豁免 9 个无 CI 硬件的 NPU*Op 与 2 个未启用 Stage 3 占位后端。
OPS_R6_EXEMPT_BACKENDS = frozenset(
    {
        "NPUSwiGLUOp",
        "NPUGELUOp",
        "NPUGELUTanhOp",
        "NPUPromptFlashAttnOp",
        "NPUGroupGemmOp",
        "NPUMoEPermuteOp",
        "NPURMSNormOp",
        "NPURoPEOp",
        "NPUSepHeadRoPEOp",
        "FlashAttnV4Op",
        "DeepGemmFloat8GroupGemmOp",
    }
)
_MOE_MODEL_FAMILIES = frozenset(
    {"deepseek_v3", "deepseek_v41", "glm52", "glm53", "gpt_oss", "qwen3", "qwen3_5", "qwen3_vl"}
)
_MIXED_DENSE_MOE_FAMILIES = frozenset({"qwen3", "qwen3_vl"})
_R15_COMPAT_EXEMPT_FILES = frozenset({"tests/model/hf/test_model_init_and_handoff.py"})
# 核心机制单测目录严禁导入任何 Rank-7 具体模型家族（含 TYPE_CHECKING 与函数体内导入）。
_CORE_TEST_FAMILY_BAN_PREFIXES = ("tests/ops/core/", "tests/module/core/", "tests/model/core/")
_FROZEN_MODEL_NON_FAMILY_EXPORTS = frozenset(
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
    }
)
# 顶层 xtuner.v1.model 冻结导出中的具体模型家族 Config 集合（内部代码与 tests/ 必须走 xtuner.v1.model.<family>）。
_FROZEN_MODEL_FAMILY_CONFIG_EXPORTS = _FROZEN_MODEL_EXPORTS - _FROZEN_MODEL_NON_FAMILY_EXPORTS
_R15_TEST_DIRS = ("tests",)
_README_BUDGETS = (
    ("xtuner/v1/ops/README.md", 60, 3600),
    ("xtuner/v1/module/README.md", 60, 3600),
    ("xtuner/v1/model/core/README.md", 60, 3600),
    ("xtuner/v1/model/hf/README.md", 60, 3600),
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
_NEW_MODEL_DIFF_CORE_PREFIXES = tuple(
    dict.fromkeys(
        (
            "xtuner/v1/ops/base.py",
            "xtuner/v1/ops/comm/",
            "xtuner/v1/ops/tensor_parallel/",
            "xtuner/v1/ops/__init__.py",
            "xtuner/v1/module/linear/",
            "xtuner/v1/module/grouped_linear/",
            "xtuner/v1/module/rms_norm/",
            "xtuner/v1/module/head/",
            "xtuner/v1/module/dispatcher/",
            "xtuner/v1/module/decoder_layer/",
            "xtuner/v1/module/rope/protocol.py",
            "xtuner/v1/module/__init__.py",
            "xtuner/v1/model/core/",
            "xtuner/v1/model/hf/",
            "xtuner/v1/model/__init__.py",
            "xtuner/v1/float8/",
            "xtuner/v1/data_proto/sequence_context.py",
            "xtuner/v1/train/sp_batch_broadcast.py",
            *_FROZEN_MODEL_SHIM_FILES,
            "xtuner/_testing/",
            "tests/ops/core/",
            "tests/ops/test_op_conformance_*.py",
            "tests/module/core/",
            "tests/module/decoder_layer/",
            "tests/module/dispatcher/",
            "tests/model/core/",
            "tests/model/hf/",
            "tests/model/_mounted_conformance.py",
            "tests/model/test_boundaries_*.py",
            "tests/model/test_synthetic_*.py",
            ".dev_scripts/check_model_boundaries.py",
            ".dev_scripts/_model_boundary_",
            ".pre-commit-config.yaml",
            ".github/workflows/",
            "ci/workflow/",
        )
    )
)
_NEW_MODEL_DIFF_ALLOWED_CORE_FILES: frozenset[str] = frozenset()

_LEGACY_SHIM_PKG_PREFIXES = (
    "xtuner.v1.model.dense",
    "xtuner.v1.model.moe",
    "xtuner.v1.model.compose",
    "xtuner.v1.ops_core",
    "xtuner.v1.module_core",
    "xtuner.v1.model_core",
    "xtuner.v1.model_hf",
    "xtuner.v1.model_registry",
)
_LEGACY_SHIM_MODEL_MODULES = (
    "base",
    "utils",
)
