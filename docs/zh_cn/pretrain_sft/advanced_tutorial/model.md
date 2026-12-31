# 模型

XTuner v1 的 `TrainEngine` 通过不同的 `TransformerConfig` 子类支持多种 Transformer 架构。下文总结了当前支持的模型（不包含 RL 相关配置）。

## 基类配置

下表列出**基类配置**，它们定义了各个模型系列或 VL 文本主干系列，并提供从 HuggingFace 加载预训练权重的 `from_hf` 接口（或由所属 Compose 配置的 `from_hf` 统一构建）。

| 基类配置 | 模型系列 | 架构类型 | 对应的 HuggingFace 模型 |
|---|---|---|---|
| `Qwen2DenseConfig` | Qwen2 Dense | Dense | `Qwen2ForCausalLM` |
| `Qwen3DenseConfig` | Qwen3 Dense | Dense | `Qwen3ForCausalLM` |
| `Qwen3_5_VLTextDenseConfig` | Qwen3.5 Dense | Dense（VL 文本主干，混合 GatedDeltaNet + gated MHA） | `Qwen3_5ForConditionalGeneration`（文本塔） |
| `DeepSeekV3Config` | DeepSeek-V3 | MoE | `DeepseekV3ForCausalLM` |
| `DeepseekV41Config` | DeepSeek-V4.1 | MoE（CSA² + SinglePassHC + Engram + DSpark） | `deepseek_v41` / `deepseek_v41_text` |
| `Glm52MoEConfig` | GLM-5.2 | MoE（DSA MLA + MTP） | `GlmMoeDsaForCausalLM` |
| `Glm53TextMoEConfig` | GLM-5.3-Flash | MoE（VL 文本主干，KDA + NoPE-DSA + mHC + MTP） | `glm5_next_text` |
| `GptOssConfig` | GPT-OSS | MoE | `GptOssForCausalLM` |
| `Qwen3MoEConfig` | Qwen3 MoE | MoE | `Qwen3MoeForCausalLM` |
| `Qwen3_5_VLTextMoEConfig` | Qwen3.5 MoE | MoE（VL 文本主干，混合 GatedDeltaNet + gated MHA，融合 3D 专家） | `Qwen3_5MoeForConditionalGeneration`（文本塔） |
| `Qwen3_5_VLTextMoESplitConfig` | Qwen3.5 MoE（Split） | MoE（VL 文本主干，逐专家拆分布局） | 转换后的拆分专家 Qwen3.5 MoE 文本塔 |

## 具体模型配置

下表列出**具体模型配置**，它们继承自上述基类（同时包含兼具基类与默认规模配置的独立配置），每个配置对应特定的模型规模或变体。

| 配置类名 | 基类 / 所属系列 | 架构类型 | 规模 / 说明 |
|---|---|---|---|
| `Qwen2Dense7BConfig` | `Qwen2DenseConfig` | Dense | 约 7B 参数 |
| `Qwen3Dense8BConfig` | `Qwen3DenseConfig` | Dense | 约 8B 参数 |
| `Qwen3Dense4BConfig` | `Qwen3DenseConfig` | Dense | 约 4B 参数 |
| `Qwen3Dense2BConfig` | `Qwen3DenseConfig` | Dense | 约 2B 参数（Qwen3-VL-2B 使用的语言塔规模） |
| `Qwen3Dense0P6BConfig` | `Qwen3DenseConfig` | Dense | 约 0.6B 参数 |
| `Qwen3VLTextDenseConfig` | `Qwen3DenseConfig` | Dense（VL 文本主干） | 通用 Qwen3-VL Dense 文本主干（由 `from_hf` 使用） |
| `Qwen3VLTextDense2BConfig` | `Qwen3Dense2BConfig` | Dense（VL 文本主干） | 约 2B 参数，用于多模态 |
| `Qwen3VLTextDense4BConfig` | `Qwen3Dense4BConfig` | Dense（VL 文本主干） | 约 4B 参数，用于多模态 |
| `Qwen3VLTextDense8BConfig` | `Qwen3Dense8BConfig` | Dense（VL 文本主干） | 约 8B 参数，用于多模态 |
| `Qwen3_5_VLTextDense4BConfig` | `Qwen3_5_VLTextDenseConfig` | Dense（VL 文本主干） | 约 4B 参数，混合 GatedDeltaNet + gated MHA，用于多模态 |
| `DeepSeekV3Config` | `MoEConfig` | MoE | 约 671B 总参 / 约 37B 激活 |
| `DeepseekV41Config` | `MoEConfig` | MoE（文本主干） | 约 748B 总参，CSA² 稀疏注意力、SinglePassHC、Engram 与 DSpark |
| `Glm52MoEConfig` | `MoEConfig` | MoE | 78 层，256 路由专家（top-8 + 1 共享专家），DSA MLA + MTP |
| `Glm53TextMoEConfig` | `MoEConfig` | MoE（VL 文本主干） | 45 层，288 路由专家（top-8 + 1 共享专家），KDA + NoPE-DSA + mHC + MTP，用于多模态 |
| `GptOss21BA3P6Config` | `GptOssConfig` | MoE | 约 21B 总参 / 约 3.6B 激活 |
| `GptOss117BA5P8Config` | `GptOssConfig` | MoE | 约 117B 总参 / 约 5.8B 激活 |
| `Qwen3MoE30BA3Config` | `Qwen3MoEConfig` | MoE | 约 30B 总参 / 约 3B 激活 |
| `Qwen3MoE235BA22Config` | `Qwen3MoEConfig` | MoE | 约 235B 总参 / 约 22B 激活 |
| `Qwen3MoEFoPEConfig` | `Qwen3MoEConfig` | MoE | FoPE（基于频率的位置编码）变体 |
| `Qwen3VLTextMoEConfig` | `Qwen3MoEConfig` | MoE（VL 文本主干） | 通用 Qwen3-VL MoE 文本主干（由 `from_hf` 使用） |
| `Qwen3VLTextMoE30BA3Config` | `Qwen3MoE30BA3Config` | MoE（VL 文本主干） | 约 30B 总参，用于多模态 |
| `Qwen3VLTextMoE235BA22Config` | `Qwen3MoE235BA22Config` | MoE（VL 文本主干） | 约 235B 总参，用于多模态 |
| `Qwen3_5_VLTextMoE35BA3BConfig` | `Qwen3_5_VLTextMoEConfig` | MoE（VL 文本主干） | 约 35B 总参 / 约 3B 激活，融合 3D 专家，用于多模态 |
| `Qwen3_5_VLTextMoE35BA3BSplitConfig` | `Qwen3_5_VLTextMoESplitConfig` | MoE（VL 文本主干） | 约 35B 总参 / 约 3B 激活，逐专家拆分布局，用于多模态 |
| `Qwen3_5_VLTextMoE397BA17BSplitConfig` | `Qwen3_5_VLTextMoESplitConfig` | MoE（VL 文本主干） | 约 397B 总参 / 约 17B 激活，逐专家拆分布局，用于多模态 |

## Compose 多模态模型

除了纯文本模型外，XTuner 还支持**多模态 Compose 模型**，它们将视觉编码器（vision encoder）、投影/对齐层（projector / aligner）和语言模型组合在一起。这些配置直接继承自 `BaseComposeConfig` 而非 `TransformerConfig`，并在内部封装了上文列出的文本模型配置。

### Compose 基类配置

| 基类配置 | 模型系列 | 模态 | 说明 |
|---|---|---|---|
| `Qwen3VLBaseConfig` | Qwen3-VL | 图像/视频 + 文本 | 基于 Qwen3 文本主干的 VL 模型 |
| `Qwen3_5_BaseConfig` | Qwen3.5-VL | 图像/视频 + 文本 | 基于 Qwen3.5 混合文本主干的 VL 模型（继承 `Qwen3VLBaseConfig`） |
| `InternVLBaseConfig` | InternVL | 图像 + 文本 | 基于 InternViT + Qwen3 的 VL 模型 |
| `InternS1BaseConfig` | InternS1 | 图像 + 文本 | 基于 InternViT + Qwen3 的科学多模态模型 |
| `DeepseekV41BaseConfig` | DeepSeek-V4.1 | 图像 + 文本 | 基于 DeepSeek-V4.1 文本主干（CSA² 稀疏注意力、SinglePassHC、Engram 与 DSpark）的 VL 模型，`from_hf` 直接从发布目录构建 |
| `Glm53BaseConfig` | GLM-5.3-Flash | 图像/视频 + 文本 | 基于 GLM-5.3-Flash 文本主干（KDA + NoPE-DSA + mHC + KPool）的 VL 模型，`from_hf` 直接从发布目录构建 |

### 具体 Compose 模型配置

| 配置类名 | Compose 基类 / 系列 | 文本模型配置 | 规模 / 说明 |
|---|---|---|---|
| `Qwen3VLMoE30BA3Config` | `Qwen3VLBaseConfig` | `Qwen3VLTextMoE30BA3Config` | 约 30B 总参，MoE VL |
| `Qwen3VLMoE235BA22Config` | `Qwen3VLBaseConfig` | `Qwen3VLTextMoE235BA22Config` | 约 235B 总参，MoE VL |
| `Qwen3VLDense2BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense2BConfig` | 约 2B 参数，Dense VL |
| `Qwen3VLDense4BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense4BConfig` | 约 4B 参数，Dense VL |
| `Qwen3VLDense8BConfig` | `Qwen3VLBaseConfig` | `Qwen3VLTextDense8BConfig` | 约 8B 参数，Dense VL |
| `Qwen3_5_VLDense4BConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextDense4BConfig` | 约 4B 参数，Dense VL |
| `Qwen3_5_VLMoE35BA3Config` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE35BA3BConfig` | 约 35B 总参 / 约 3B 激活，MoE VL |
| `Qwen3_5_VLMoE35BA3SplitConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE35BA3BSplitConfig` | 约 35B 总参 / 约 3B 激活，拆分专家 MoE VL |
| `Qwen3_5_VLMoE397BA17SplitConfig` | `Qwen3_5_BaseConfig` | `Qwen3_5_VLTextMoE397BA17BSplitConfig` | 约 397B 总参 / 约 17B 激活，拆分专家 MoE VL |
| `Qwen3_5TimeSeriesMoE35BA3Config` | `Qwen3_5_VLMoE35BA3Config` | `Qwen3_5_VLTextMoE35BA3BConfig` | 约 35B 总参 / 约 3B 激活，时序 + VL MoE |
| `InternVL3P5Dense8BConfig` | `InternVLBaseConfig` | `Qwen3Dense8BConfig` | 约 8B 参数，Dense VL |
| `InternVL3P5MoE30BA3Config` | `InternVLBaseConfig` | `Qwen3MoE30BA3Config` | 约 30B 总参，MoE VL |
| `InternVL3P5Dense1BConfig` | `InternVLBaseConfig` | `Qwen3Dense0P6BConfig` | 约 1B 参数，Dense VL |
| `InternS1Config` | `InternS1BaseConfig` | `Qwen3MoE235BA22Config` | 约 235B 总参，MoE 多模态 |
| `InternS1MiniConfig` | `InternS1BaseConfig` | `Qwen3Dense8BConfig` | 约 8B 参数，Dense 多模态 |

## 继承关系

下图展示了 `TrainEngine` 支持的所有配置类的完整继承层级，包括 `TransformerConfig` 和 `BaseComposeConfig` 两大分支。

```text
XTunerBaseModelConfig
├── TransformerConfig
│   ├── Dense 模型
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
│   └── MoE 模型（经由 MoEConfig）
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
