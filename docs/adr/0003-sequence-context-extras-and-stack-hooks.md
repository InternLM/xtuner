---
status: accepted
---

# Frozen `SequenceContext` Standard Media, `ContextExtra` Isolation, and `StackHooks`

We keep the six widely-used multimodal fields (`pixel_values`, `image_grid_thw`, `pixel_values_videos`, `video_grid_thw`, `mm_token_type_ids`, `num_img_tokens`) at the top level of `SequenceContext` to avoid churning RL/OPD pipelines and existing VLMs, while freezing `mm_token_type_ids` to canonical `ModalityId` (`0=TEXT, 1=IMAGE, 2=VIDEO, 3=AUDIO`), driving `.to()`/`.split()`/`.copy()`/`.data` from a single field registry, and isolating all model-private payloads into `SequenceContext.extras` via a `ContextExtra` (`to`, `split_sp`, `cat`, `to_broadcast_payload` / `from_broadcast_payload`) protocol. In parallel, `TransformerBackbone` exposes a `StackHooks[MetaT, CarryT]` seam separating non-differentiable **Static Stack Meta** from tensor-only **Dynamic Carry** so cross-layer mechanisms (DeepStack, DSA top-k sharing/offload, CSA², mHC, Engram) plug into one unified stack loop without copying `TransformerBackbone.forward`.

## Considered Options

- **Option 4A (Nest standard media fields into `seq_ctx.media: MediaBatch | None`)**: slightly cleaner top-level `SequenceContext`, but breaks every existing SFT collator, VLM forward, and RL/OPD caller (`TrainTeacherManager`, `TrainBatch`, `PackSpec`) for minimal structural gain over freezing top-level semantics + `extras`.

## Consequences

- No model may add model-private attributes to `SequenceContext` or redefine `ModalityId` integer values; model-specific payloads (e.g., Qwen3-VL `DeepStackExtra`, DeepSeek-V4.1 `V41ImageMarkersExtra`) must implement `ContextExtra`, including `to_broadcast_payload()` / `from_broadcast_payload()` so `sp_batch_broadcast.py` recursively extracts embedded tensors for direct NCCL broadcast without raising `TypeError` or pickling tensors.
- Single-source field tables with explicit H2D transfer policies (keeping `pixel_values` / `pixel_values_videos` on CPU during `.to(device)` and computing exact tail-only SP `num_padding`) guarantee SP metadata (`_shard_start`, `_shard_size`, `raw_num_padding`, `_raw_*`, `extras`) never drifts across `.data`, `.copy()`, `.to()`, `.split()`, and `.cat()`.
- To avoid PyTorch 2.8+ FSDP2 `_apply_to_tensors` `dataclasses.replace` overhead while preserving both `sp_batch_broadcast.py` (`vars(value)` / `ctx.__dict__.update`) and reentrant Activation Checkpointing autograd edges: `SequenceContext` MUST remain a plain `__dict__` non-`@dataclass` class (never `@dataclass` and never `__slots__`-only), `Static Stack Meta` and `ContextExtra` classes MUST NOT use `@dataclass` (plain `__slots__` classes), and `Dynamic Carry` MUST be a `NamedTuple` (or registered PyTree node) containing tensors only.
- `StackHooks.offload_tensors_for_layer` MUST obey the last-consumer invariant: because `activation_offload.py` calls in-place `tensor.storage().resize_(0)` on the next window, cross-layer `Dynamic Carry` tensors may only be returned for offload at their final consumer layer.
- `StackHooks[MetaT, CarryT, AccT]` threads explicit `(static_meta, carry, stack_acc)` arguments: `before_stack(hidden_states, seq_ctx) -> (hidden_states, static_meta, carry, stack_acc)` prepares per-forward state; `before_layer(layer_idx, static_meta, carry, stack_acc) -> CarryT | None` runs outside `CheckpointWrapper` to prepare per-layer `carry`; each decoder layer is called with explicit `static_meta=...` and `carry=...` keyword arguments and returns `LayerForwardOutput(hidden_states, router_results, next_carry, tap_feature)`; `on_layer_end(layer_idx, hidden_states, layer_out, static_meta, carry, stack_acc) -> (hidden_states, next_carry)` runs outside `CheckpointWrapper` to collect `tap_feature` into `stack_acc`, inject DeepStack features, or launch prefetch. Stateless `extract_draft_context(hidden_states, static_meta, carry, stack_acc) -> Any` hands captured multi-layer features to a `DraftHead` ABC instance without mutable hook attributes, `after_stack(hidden_states, static_meta, carry, stack_acc)` finalizes stack output before draft/norm, and `layer_schedule(layer_keys)` defaults to identity for future Looped schedules.

## Stage-2.5 Amendment

- The per-layer context envelope is replaced by explicit `(static_meta, carry)` keyword arguments on `DecoderLayer.forward` plus the 4-field `LayerForwardOutput` return value; side accumulators live in `stack_acc` (third generic parameter `AccT`) managed outside activation checkpointing.
- `MoEFFN` in `layer.mlp` is driven purely by `BaseMoEDecoderLayer.forward` (see [ADR-0002](0002-unified-mlp-slot-and-self-contained-layer-modules.md)); `StackHooks` never injects callbacks into `MoEFFN`, and `DraftHead` is a concrete `nn.Module` ABC in `xtuner/v1/module/decoder_layer/draft_head.py`.
