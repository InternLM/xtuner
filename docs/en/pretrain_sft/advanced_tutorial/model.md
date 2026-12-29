# Model

XTuner v1's `TrainEngine` supports a variety of Transformer architectures through different `TransformerConfig` subclasses. The documentation below summarizes the currently supported models (RL-related configs are excluded).

## Base Config Classes

The following table lists the **base config classes** that define each model family or VL text backbone family. They provide the `from_hf` interface (or are constructed via their parent compose config's `from_hf`) for loading pretrained weights from HuggingFace.

| Base Config Class | Model Family | Architecture Type | HuggingFace Counterpart |
|---|---|---|---|
| `Qwen2DenseConfig` | Qwen2 Dense | Dense | `Qwen2ForCausalLM` |
| `Qwen3DenseConfig` | Qwen3 Dense | Dense | `Qwen3ForCausalLM` |
| `Qwen3_5_VLTextDenseConfig` | Qwen3.5 Dense | Dense (VL backbone, hybrid GatedDeltaNet + gated MHA) | `Qwen3_5ForConditionalGeneration` (text tower) |
| `DeepSeekV3Config` | DeepSeek-V3 | MoE | `DeepseekV3ForCausalLM` |
| `DeepseekV41Config` | DeepSeek-V4.1 | MoE (CSA² + SinglePassHC + Engram + DSpark) | `deepseek_v41` / `deepseek_v41_text` |
| `Glm52MoEConfig` | GLM-5.2 | MoE (DSA MLA + MTP) | `GlmMoeDsaForCausalLM` |
| `Glm53TextMoEConfig` | GLM-5.3-Flash | MoE (VL backbone, KDA + NoPE-DSA + mHC + MTP) | `glm5_next_text` |
| `GptOssConfig` | GPT-OSS | MoE | `GptOssForCausalLM` |
| `Qwen3MoEConfig` | Qwen3 MoE | MoE | `Qwen3MoeForCausalLM` |
| `Qwen3_5_VLTextMoEConfig` | Qwen3.5 MoE | MoE (VL backbone, hybrid GatedDeltaNet + gated MHA, fused 3D experts) | `Qwen3_5MoeForConditionalGeneration` (text tower) |
| `Qwen3_5_VLTextMoESplitConfig` | Qwen3.5 MoE (Split) | MoE (VL backbone, per-expert split layout) | Converted split-expert Qwen3.5 MoE text tower |

## Concrete Model Configs

The following table lists the **concrete model configs** that inherit from the base classes above (as well as standalone configs that serve as both base and concrete defaults). Each config corresponds to a specific model scale or variant.

| Config Class | Base Class / Family | Architecture Type | Scale / Notes |
|---|---|---|---|
| `Qwen2Dense7BConfig` | `Qwen2DenseConfig` | Dense | ~7B parameters |
| `Qwen3Dense8BConfig` | `Qwen3DenseConfig` | Dense | ~8B parameters |
| `Qwen3Dense4BConfig` | `Qwen3DenseConfig` | Dense | ~4B parameters |
| `Qwen3Dense2BConfig` | `Qwen3DenseConfig` | Dense | ~2B parameters (language-tower size used by Qwen3-VL-2B) |
| `Qwen3Dense0P6BConfig` | `Qwen3DenseConfig` | Dense | ~0.6B parameters |
| `Qwen3VLTextDenseConfig` | `Qwen3DenseConfig` | Dense (VL backbone) | Generic Qwen3-VL dense text backbone (used by `from_hf`) |
| `Qwen3VLTextDense2BConfig` | `Qwen3Dense2BConfig` | Dense (VL backbone) | ~2B parameters, for multimodal |
| `Qwen3VLTextDense4BConfig` | `Qwen3Dense4BConfig` | Dense (VL backbone) | ~4B parameters, for multimodal |
| `Qwen3VLTextDense8BConfig` | `Qwen3Dense8BConfig` | Dense (VL backbone) | ~8B parameters, for multimodal |
| `Qwen3_5_VLTextDense4BConfig` | `Qwen3_5_VLTextDenseConfig` | Dense (VL backbone) | ~4B parameters, hybrid GatedDeltaNet + gated MHA, for multimodal |
| `DeepSeekV3Config` | `MoEConfig` | MoE | ~671B total / ~37B activated |
| `DeepseekV41Config` | `MoEConfig` | MoE (text backbone) | ~748B total, CSA² sparse attention, SinglePassHC, Engram & DSpark |
| `Glm52MoEConfig` | `MoEConfig` | MoE | 78 layers, 256 routed experts (top-8 + 1 shared), DSA MLA + MTP |
| `Glm53TextMoEConfig` | `MoEConfig` | MoE (VL backbone) | 45 layers, 288 routed experts (top-8 + 1 shared), KDA + NoPE-DSA + mHC + MTP, for multimodal |
| `GptOss21BA3P6Config` | `GptOssConfig` | MoE | ~21B total / ~3.6B activated |
| `GptOss117BA5P8Config` | `GptOssConfig` | MoE | ~117B total / ~5.8B activated |
| `Qwen3MoE30BA3Config` | `Qwen3MoEConfig` | MoE | ~30B total / ~3B activated |
| `Qwen3MoE235BA22Config` | `Qwen3MoEConfig` | MoE | ~235B total / ~22B activated |
| `Qwen3MoEFoPEConfig` | `Qwen3MoEConfig` | MoE | FoPE (Frequency-based Position Embedding) variant |
| `Qwen3VLTextMoEConfig` | `Qwen3MoEConfig` | MoE (VL backbone) | Generic Qwen3-VL MoE text backbone (used by `from_hf`) |
| `Qwen3VLTextMoE30BA3Config` | `Qwen3MoE30BA3Config` | MoE (VL backbone) | ~30B total, for multimodal |
| `Qwen3VLTextMoE235BA22Config` | `Qwen3MoE235BA22Config` | MoE (VL backbone) | ~235B total, for multimodal |
| `Qwen3_5_VLTextMoE35BA3BConfig` | `Qwen3_5_VLTextMoEConfig` | MoE (VL backbone) | ~35B total / ~3B activated, fused 3D experts, for multimodal |
| `Qwen3_5_VLTextMoE35BA3BSplitConfig` | `Qwen3_5_VLTextMoESplitConfig` | MoE (VL backbone) | ~35B total / ~3B activated, per-expert split layout, for multimodal |
| `Qwen3_5_VLTextMoE397BA17BSplitConfig` | `Qwen3_5_VLTextMoESplitConfig` | MoE (VL backbone) | ~397B total / ~17B activated, per-expert split layout, for multimodal |

## Compose Models

In addition to pure text models, XTuner also supports **multimodal compose models** that combine a vision encoder, a projector/aligner, and a language model. These configs inherit from `BaseComposeConfig` rather than `TransformerConfig` directly, and wrap the text configs listed above.

### Compose Base Config Classes

| Base Config Class | Model Family | Modality | Description |
|---|---|---|---|
| `Qwen3VLBaseConfig` | Qwen3-VL | Image / Video + Text | VL model based on Qwen3 text backbone |
| `Qwen3_5_BaseConfig` | Qwen3.5-VL | Image / Video + Text | VL model based on Qwen3.5 hybrid text backbone (inherits `Qwen3VLBaseConfig`) |
| `InternVLBaseConfig` | InternVL | Image + Text | VL model based on InternViT + Qwen3 |
| `InternS1BaseConfig` | InternS1 | Image + Text | Science multimodal model based on InternViT + Qwen3 |
| `DeepseekV41BaseConfig` | DeepSeek-V4.1 | Image + Text | VL model on the DeepSeek-V4.1 text backbone (CSA² sparse attention, SinglePassHC, Engram & DSpark); `from_hf` builds it directly from the released checkpoint |
| `Glm53BaseConfig` | GLM-5.3-Flash | Image / Video + Text | VL model on the GLM-5.3-Flash text backbone (KDA + NoPE-DSA + mHC + KPool); `from_hf` builds it directly from the released checkpoint |

### Concrete Compose Model Configs

| Config Class | Compose Base / Family | Text Config | Scale / Notes |
|---|---|---|---|
| `Qwen3VLMoE30BA3Config` | `Qwen3VLBaseConfig` | `Qwen3VLTextMoE30BA3Config` | ~30B total, MoE VL |
| `Qwen3VLMoE235BA22Config` | `Qwen3VLBaseConfig` | `Qwen3VLTextMoE235BA22Config` | ~235B total, MoE VL |
| `Qwen3VLDense2BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense2BConfig` | ~2B parameters, Dense VL |
| `Qwen3VLDense4BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense4BConfig` | ~4B parameters, Dense VL |
| `Qwen3VLDense8BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense8BConfig` | ~8B parameters, Dense VL |
| `Qwen3_5_VLDense4BConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextDense4BConfig` | ~4B parameters, Dense VL |
| `Qwen3_5_VLMoE35BA3Config` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE35BA3BConfig` | ~35B total / ~3B activated, MoE VL |
| `Qwen3_5_VLMoE35BA3SplitConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE35BA3BSplitConfig` | ~35B total / ~3B activated, split-expert MoE VL |
| `Qwen3_5_VLMoE397BA17SplitConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE397BA17BSplitConfig` | ~397B total / ~17B activated, split-expert MoE VL |
| `Qwen3_5TimeSeriesMoE35BA3Config` | `Qwen3_5_VLMoE35BA3Config` | `Qwen3_5_VLTextMoE35BA3BConfig` | ~35B total / ~3B activated, Time-Series + VL MoE |
| `InternVL3P5Dense8BConfig` | `InternVLBaseConfig` | `Qwen3Dense8BConfig` | ~8B parameters, Dense VL |
| `InternVL3P5MoE30BA3Config` | `InternVLBaseConfig` | `Qwen3MoE30BA3Config` | ~30B total, MoE VL |
| `InternVL3P5Dense1BConfig` | `InternVLBaseConfig` | `Qwen3Dense0P6BConfig` | ~1B parameters, Dense VL |
| `InternS1Config` | `InternS1BaseConfig` | `Qwen3MoE235BA22Config` | ~235B total, MoE multimodal |
| `InternS1MiniConfig` | `InternS1BaseConfig` | `Qwen3Dense8BConfig` | ~8B parameters, Dense multimodal |

## Inheritance Hierarchy

The following diagram shows the complete inheritance hierarchy of all config classes supported by `TrainEngine`, including both `TransformerConfig` and `BaseComposeConfig` branches.

```text
XTunerBaseModelConfig
├── TransformerConfig
│   ├── Dense Models
│   │   ├── Qwen2DenseConfig
│   │   │   └── Qwen2Dense7BConfig
│   │   ├── Qwen3DenseConfig
│   │   │   ├── Qwen3Dense0P6BConfig
│   │   │   ├── Qwen3Dense2BConfig
│   │   │   │   └── Qwen3VLTextDense2BConfig
│   │   │   ├── Qwen3Dense4BConfig
│   │   │   │   └── Qwen3VLTextDense4BConfig
│   │   │   ├── Qwen3Dense8BConfig
│   │   │   │   └── Qwen3VLTextDense8BConfig
│   │   │   └── Qwen3VLTextDenseConfig
│   │   └── Qwen3_5_VLTextDenseConfig
│   │       └── Qwen3_5_VLTextDense4BConfig
│   └── MoE Models (via MoEConfig)
│       ├── DeepSeekV3Config
│       ├── DeepseekV41Config
│       ├── Glm52MoEConfig
│       ├── Glm53TextMoEConfig
│       ├── GptOssConfig
│       │   ├── GptOss21BA3P6Config
│       │   └── GptOss117BA5P8Config
│       ├── Qwen3MoEConfig
│       │   ├── Qwen3MoE30BA3Config
│       │   │   └── Qwen3VLTextMoE30BA3Config
│       │   ├── Qwen3MoE235BA22Config
│       │   │   └── Qwen3VLTextMoE235BA22Config
│       │   ├── Qwen3MoEFoPEConfig
│       │   └── Qwen3VLTextMoEConfig
│       ├── Qwen3_5_VLTextMoEConfig
│       │   └── Qwen3_5_VLTextMoE35BA3BConfig
│       └── Qwen3_5_VLTextMoESplitConfig
│           ├── Qwen3_5_VLTextMoE35BA3BSplitConfig
│           └── Qwen3_5_VLTextMoE397BA17BSplitConfig
└── BaseComposeConfig
    ├── DeepseekV41BaseConfig
    ├── Glm53BaseConfig
    ├── InternS1BaseConfig
    │   ├── InternS1Config
    │   └── InternS1MiniConfig
    ├── InternVLBaseConfig
    │   ├── InternVL3P5Dense1BConfig
    │   ├── InternVL3P5Dense8BConfig
    │   └── InternVL3P5MoE30BA3Config
    └── Qwen3VLBaseConfig
        ├── Qwen3VLDense2BConfig
        ├── Qwen3VLDense4BConfig
        ├── Qwen3VLDense8BConfig
        ├── Qwen3VLMoE30BA3Config
        ├── Qwen3VLMoE235BA22Config
        └── Qwen3_5_BaseConfig
            ├── Qwen3_5_VLDense4BConfig
            ├── Qwen3_5_VLMoE35BA3Config
            │   └── Qwen3_5TimeSeriesMoE35BA3Config
            ├── Qwen3_5_VLMoE35BA3SplitConfig
            └── Qwen3_5_VLMoE397BA17SplitConfig
```
