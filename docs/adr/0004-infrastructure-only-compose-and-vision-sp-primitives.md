---
status: accepted
---

# Infrastructure-Only `BaseComposeModel`, `inputs_embeds` Priority, and Composable Vision-SP / VL-Pack Primitives

We make `BaseComposeModel` an infrastructure-only multi-tower container driven by declarative `named_towers() -> tuple[TowerSpec, ...]` and `prefetch_chain()`, while each VLM writes its own linear `forward()` composing shared **Vision SP Sharder** primitives (`PatchSequenceSharder`, `ImageFrameSharder`) and zero-sync splice helpers. Simultaneously, `TransformerBackbone._embed_inputs` prioritizes `inputs_embeds` while preserving `seq_ctx.input_ids`, all towers and backbones expose `fsdp_block_groups()` consumed uniformly by `FSDPSharder`, and `collator.py` converges onto one `pack_vl_instances(..., adapter=MediaPackAdapter)` skeleton.

## Considered Options

- **Option 5A (Template-method 3-tower `BaseComposeModel.forward`)**: slightly reduces boilerplate for standard image-text VLMs, but fights non-standard multimodal flows (DeepStack multi-layer injection, mixed image+video packs, future Audio/Omni 4-tower models).

## Consequences

- `BaseComposeModel` derives its default `prefetch_chain()` dynamically from `named_towers()` (chaining `embed_tokens -> each non-None non-language tower's first/last FSDP block -> language_model -> layers["0"]`), keeping FSDP prefetch alignment cleanly for both 3-tower VLMs and future 4-tower Omni models even when the language backbone still needs `input_ids` (Engram, CSA²), eliminating side-channel `self.images` state in text backbones.
- RL `WeightIterator` queries `compose_model.iter_weight_sync_towers(language_only=...)` instead of hardcoding 3-tuples or `isinstance(model, Qwen3VLForConditionalGeneration)`.
- Vision towers automatically receive intra-block FSDP sharding/prefetch via `FSDPSharder` over each tower's `fsdp_block_groups()` (and cross-tower edges from `BaseComposeModel.prefetch_chain()`); all VL collators uniformly drop dirty samples to a no-loss placeholder instead of crashing distributed training.
- DeepSeek-V4.1 retains `ImageFrameSharder` (whole-image partitioning across SP ranks) without pre-packing/block-major preprocessing changes; `PatchSequenceSharder` remains dedicated to merge-aligned patch models (Qwen3-VL, GLM-5.3).

## Stage-2.5 Amendment

- FSDP grouping is fully declarative: `BaseModel.fsdp_block_groups(fsdp_config)` returns `FSDPBlockGroup` entries over `ParallelTopology` meshes, `DraftHead.fsdp_block_group(...)` contributes draft specs, and `FSDPSharder.shard(root, plan: FSDPShardPlan)` applies the assembled FSDP + `PrecisionPolicy` plan without per-tower special helpers or parent back-pointers. `BaseComposeModel.prefetch_chain()` derives cross-tower edges from `named_towers()` + `fsdp_block_groups()` (and skips non-language tower edges when `only_llm_forward=True`).
- `TowerSpec` is a 5-field frozen dataclass `(name, module, hf_save_prefix, is_language, config_scope)`: `config_scope` (`"text_config"` for language, `"vision_config"` for vision, `"root"` for projector/root, `"audio_config"` for audio) drives scoped `quantization_config` cleanup and `config.json` patch application.
- Per `D4`, `BaseModel.fully_shard` and `BaseComposeModel.fully_shard` retain 1D global FSDP (`ParallelTopology.build(simple_1d=True)`) matching `main`; non-language sub-towers and vision HSDP are not split differently in Stage 2.
