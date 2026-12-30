---
name: xtuner-sync-supported-models
description: Synchronize xtuner's supported model documentation (docs/en/pretrain_sft/advanced_tutorial/model.md and docs/zh_cn/pretrain_sft/advanced_tutorial/model.md) with the actual Config classes defined under xtuner/v1/model/. Use when (1) new TransformerConfig, MoEConfig, or BaseComposeConfig subclasses are added, removed, or renamed in xtuner/v1/model/, (2) existing model configs change their inheritance hierarchy, scale, or HuggingFace counterpart, or (3) a code review or user request points out that model.md is out of sync with the codebase.
---

# Update XTuner Supported Model Docs

Keep the English and Chinese `model.md` files synchronized with the actual Config classes in `xtuner/v1/model/` (with base hierarchy resolved from `xtuner/v1/model/core/`).

## Scan the Codebase

Run the bundled scan script from the xtuner project root to discover all top-level model Config classes and their inheritance:

```bash
python3 .agents/skills/xtuner-sync-supported-models/scripts/scan_model_configs.py .
```

The script scans both `xtuner/v1/model/core/` (to resolve the `XTunerBaseModelConfig` → `TransformerConfig` / `MoEConfig` / `BaseComposeConfig` base chain) and family packages under `xtuner/v1/model/`, and filters out non-top-level component sub-configs (`*VisionConfig`, `*ProjectorConfig`, `*AlignerConfig`, `CSA2Config`, `EngramConfig`, `*MTPConfig`, `*LossConfig`, `*RouterConfig`, `*MLAConfig`, `HeadConfig`).

It outputs JSON with three keys:
- `core_bases`: core hierarchy classes from `xtuner/v1/model/core/` (`XTunerBaseModelConfig`, `TransformerConfig`, `MoEConfig`, `BaseComposeConfig`)
- `configs`: list of every supported model `*Config` class under `xtuner/v1/model/` with its `parents`, `category` (`dense` / `moe` / `compose`), and `file` path
- `children`: parent-to-children mapping for the full hierarchy tree starting at `XTunerBaseModelConfig`

## What to Update

Compare the script output against the two files:
- `docs/en/pretrain_sft/advanced_tutorial/model.md`
- `docs/zh_cn/pretrain_sft/advanced_tutorial/model.md`

Both files share the same structure and must stay in sync:

1. **Base Config Classes** — configs that directly inherit from `TransformerConfig` or `MoEConfig` (excluding `MoEConfig` itself) and define a model family or VL text backbone family
2. **Concrete Model Configs** — fixed-scale subclasses (plus standalone base+concrete configs such as `DeepSeekV3Config`, `DeepseekV41Config`, `Glm52MoEConfig`, `Glm53TextMoEConfig`)
3. **Compose Models** — multimodal configs that inherit from `BaseComposeConfig`
4. **Inheritance Hierarchy** — a text tree showing the full `XTunerBaseModelConfig` hierarchy matching `children`

### Rules for the Base Config table

Include direct descendants of `TransformerConfig` and `MoEConfig` that define a model family or VL text tower base:
- Dense bases: `Qwen2DenseConfig`, `Qwen3DenseConfig`, `Qwen3_5_VLTextDenseConfig`
- MoE bases: `DeepSeekV3Config`, `DeepseekV41Config`, `Glm52MoEConfig`, `Glm53TextMoEConfig`, `GptOssConfig`, `Qwen3MoEConfig`, `Qwen3_5_VLTextMoEConfig`, `Qwen3_5_VLTextMoESplitConfig`

Exclude from the base table:
- `MoEConfig` — it is an intermediate core class in `xtuner/v1/model/core/`, not a usable model family

### Rules for the Concrete Model table

Include every concrete subclass that has fixed parameter defaults, plus standalone configs that are both base and concrete (`DeepSeekV3Config`, `DeepseekV41Config`, `Glm52MoEConfig`, `Glm53TextMoEConfig`). For each row note:
- `Config Class`
- `Base Class / Family`
- `Architecture Type`: `Dense`, `MoE`, `Dense (VL backbone)`, `MoE (VL backbone)`
- `Scale / Notes`: parameter count or layer/expert defaults; for VL backbones note "for multimodal"

### Rules for the Compose Models section

Include two sub-tables:
1. **Compose Base Config Classes** — `Qwen3VLBaseConfig`, `Qwen3_5_BaseConfig`, `InternVLBaseConfig`, `InternS1BaseConfig`, `DeepseekV41BaseConfig`, `Glm53BaseConfig`
2. **Concrete Compose Model Configs** — every concrete subclass of the compose bases above; for each row note the wrapped `Text Config` and scale/variant

### Rules for the Inheritance Hierarchy tree

Rebuild the tree from `XTunerBaseModelConfig` using `children` from `scan_model_configs.py`, grouping `TransformerConfig` children into **Dense Models** and **MoE Models (via MoEConfig)** alongside the **BaseComposeConfig** branch:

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

When new configs are added, insert them into the appropriate branch following the same indentation style.

## Translation Notes

Keep the Chinese `model.md` (`docs/zh_cn/...`) structurally identical to the English one. Translate:
- Section headings
- Table header cells
- Description cells (e.g., "Image / Video + Text" → "图像/视频 + 文本")
- Scale descriptions (e.g., "~7B parameters" → "约 7B 参数", "FoPE variant" → "FoPE 变体")

Do **not** translate Config class names, file paths, or code identifiers.
