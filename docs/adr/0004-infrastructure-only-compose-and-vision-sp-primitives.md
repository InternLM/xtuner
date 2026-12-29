---
status: accepted
---

# Infrastructure-Only `BaseComposeModel`, `inputs_embeds` Priority, and Composable Vision-SP / VL-Pack Primitives

We make `BaseComposeModel` an infrastructure-only multi-tower container driven by declarative `named_towers() -> tuple[TowerSpec, ...]` and `prefetch_chain()`, while each VLM writes its own linear `forward()` composing shared **Vision SP Sharder** primitives (`PatchSequenceSharder`, `ImageFrameSharder`) and zero-sync splice helpers. Simultaneously, `TransformerBackbone._embed_inputs` prioritizes `inputs_embeds` while preserving `seq_ctx.input_ids`, vision towers expose `iter_fsdp_blocks()` to a single shared `shard_vision_tower` helper, and `collator.py` converges onto one `pack_vl_instances(..., adapter=MediaPackAdapter)` skeleton.

## Considered Options

- **Option 5A (Template-method 3-tower `BaseComposeModel.forward`)**: slightly reduces boilerplate for standard image-text VLMs, but fights non-standard multimodal flows (DeepStack multi-layer injection, mixed image+video packs, future Audio/Omni 4-tower models).

## Consequences

- `BaseComposeModel` derives its default `prefetch_chain()` dynamically from `named_towers()` (chaining `embed_tokens -> each non-None non-language tower's first/last FSDP block -> language_model -> layers["0"]`), keeping FSDP prefetch alignment cleanly for both 3-tower VLMs and future 4-tower Omni models even when the language backbone still needs `input_ids` (Engram, CSA²), eliminating side-channel `self.images` state in text backbones.
- RL `WeightIterator` queries `compose_model.iter_weight_sync_towers(language_only=...)` instead of hardcoding 3-tuples or `isinstance(model, Qwen3VLForConditionalGeneration)`.
- Vision towers automatically receive intra-block FSDP prefetch via `shard_vision_tower`; all VL collators uniformly drop dirty samples to a no-loss placeholder instead of crashing distributed training.
- DeepSeek-V4.1 retains `ImageFrameSharder` (whole-image partitioning across SP ranks) without pre-packing/block-major preprocessing changes; `PatchSequenceSharder` remains dedicated to merge-aligned patch models (Qwen3-VL, GLM-5.3).
