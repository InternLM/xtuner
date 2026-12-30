# XTuner Model Architecture

Domain vocabulary and architectural boundaries for onboarding, training, and synchronizing models in XTuner v1 across SFT, RL, FSDP/EP, and inference-engine weight sync.

## Language

### Model Layers & Lifecycle

**Model Facade**:
The thin pure-domain `BaseModel` (`xtuner/v1/model/core/base.py`, storing zero HuggingFace fields on `self`) that exposes FSDP sharding, gradient reduction, precision policy, compile policy, multi-tower optimizer parameter-role aggregation (`collect_optim_param_roles`), and thin 1-line `CheckpointService` delegations (`from_hf`, `save_hf`, `iter_hf_weight_batches`) to engines and trainers without embedding model-specific math or `transformers`/`safetensors` dependencies.
_Avoid_: God base class, monolithic model base, storing HF JSON or key-mapping dicts inside `model/core`

**Transformer Backbone**:
The unified sequence-model skeleton (`embed_tokens` → `rotary_emb` → layer stack → `norm` → head → optional MTP) shared across dense, MoE, and hybrid-layer models, replacing split `Dense` and `MoE` backbones.
_Avoid_: Separate Dense/MoE base hierarchies

**Model Family**:
A concrete model implementation (e.g., `Qwen3`, `GLM-5.3`, `DeepSeek-V4.1`) that declares its config, HF key/layout adapter, and only the genuinely novel layer or attention modules it needs.
_Avoid_: Model fork, model subclass pyramid

**MoE FFN**:
A self-contained `nn.Module` (`MoEFFN` in `xtuner/v1/module/decoder_layer/`, Rank 3) mounted at `layer.mlp` (symmetric with `DenseMLP`, aligned with HF `.mlp.`, and decoupled from `model.core.MoERuntime` by receiving only `dispatcher` and `is_ep_enabled`) that owns `gate`, `experts` (`MoEBlock`, always invoked via `self.experts(...)` to preserve the FSDP2 `dp2ep` unshard/reshard boundary), `shared_experts`, `dispatcher`, standard single-batch PyTorch `forward`, Domino `pre_dispatch`/`forward_domino` micro-batch primitives (orchestrated at the layer level by `forward_domino_moe_layer` while normal single-batch forward stays inline in `DecoderLayer.forward`), MoonEP pre-attention `prepare_layer_inputs`, and UltraEP `ExpertWeightLayout`.
_Avoid_: Flat layer-attached experts/gate, `MoEDecoderLayer` inheritance templates, importing `MoERuntime` inside `module/`, or bypassing `MoEBlock.__call__`

**Residual Connector**:
A self-contained `nn.Module` mounted on a decoder layer's residual slots (e.g., `PlainResidual`, `HyperConnection`/mHC, `SinglePassHC`) that owns its own parameters, `init_weights()`, and `fp32_param_names` instead of registering parameters onto the parent layer.
_Avoid_: `attach_params` injection, layer-level `_register_hc_params` helpers

**Standard Decoder Layer**:
The single unified `StandardDecoderLayer` shared across dense, MoE, hybrid-attention, 4-Norm Sandwich, single-operator (attention-only / MoE-only), and mHC models by composing optional `Attention`, optional `self.mlp` (`DenseMLP` or `MoEFFN`), optional post-subblock norms, and **Residual Connectors** (registering only non-`None` slots so `state_dict` stays clean).
_Avoid_: Separate `DenseDecoderLayer` / `MoEDecoderLayer` subclasses per model

**Custom Frontier Layer**:
A standalone linear `nn.Module` decoder layer for genuinely non-standard layer topologies (e.g., DeepSeek-V4.1 with Single-Pass HC + Engram + CSA²) that composes `MoEFFN`, `Attention`, and `Residual Connector` directly without subclassing **Standard Decoder Layer**.
_Avoid_: Subclassing `MoEDecoderLayer` with `residual` / `attention_kwargs` state smuggling

**Draft Head**:
An optional auxiliary speculative/multi-token prediction module implementing `DraftHeadProtocol` — covering both sequential autoregressive `MTPBlock` (mounted at `self.mtp_block`) and block-parallel drafters such as DeepSeek-V4.1 `DSpark` or EAGLE-3 (mounted as an `nn.ModuleList` subclass at `self.mtp` to preserve `mtp.{i}.*` keys) — fed statelessly via `StackHooks.extract_draft_context`, uniformly sharded/prefetched/AC-budgeted by `FSDPTopology` (ensuring `layers[-1]` reshards), and supporting native `freeze_backbone` and heterogeneous expert counts across single-batch and Domino micro-batch training.
_Avoid_: Hardcoding sequential `self.mtp_block` in backbone forward/FSDP, mutating `StackHooks` lists across stages, or copying 110-line `_forward` overrides per drafter

### Multimodal Compose & Data Packing

**Compose Model**:
An infrastructure-only multi-tower container (`BaseComposeModel`) that manages tower registration (`named_towers()`), dynamically derived cross-tower FSDP prefetch (`prefetch_chain()`, skipping `None` towers for 3-tower VLMs and 4-tower Omni models alike), HF save/load, gradient reduction, and RL weight-sync ordering without imposing a rigid `forward()` template.
_Avoid_: Hardcoded 3-tower `forward()` templates, `isinstance(model, Qwen3VL)` checks in `WeightIterator`

**Tower Spec**:
A declarative entry `(name, module, hf_save_prefix, is_language)` exposed by a **Compose Model** so FSDP, Checkpoint IO, and RL `WeightIterator` handle 3-tower VLMs and future multi-tower Omni models uniformly.
_Avoid_: Hardcoded `(language_model, vision_tower, multi_modal_projector)` tuples across engines

**Vision SP Sharder**:
A reusable sequence-parallel distribution primitive for vision towers — either `PatchSequenceSharder` (merge-aligned patch sharding + Ulysses all-to-all, for Qwen3-VL / GLM-5.3) or `ImageFrameSharder` (whole-image partitioning + differentiable gather/unpad, for InternS1 / DeepSeek-V4.1) — keeping grid metadata on CPU to eliminate host syncs.
_Avoid_: Per-VLM `_GatherImages` autograd functions, repeated `.cpu().tolist()` syncs

**Media Pack Adapter**:
A compact per-model adapter plugged into the shared `pack_vl_instances` VL collator skeleton to validate/attach media tensors and model-private **Context Extras** while uniformly enforcing non-crashing dirty-sample fallback.
_Avoid_: 10-argument boolean collator helpers, raising on single dirty samples during distributed training

### Shared-Infra Isolation

**Model-Private Extension**:
A model-specific behavior or frontier operator (e.g., V4.1 `vision_bias` router, CSA² / MSA / RelPos kernels in `xtuner/v1/model/<family>/ops/`, checkpoint-specific weight dequantization, GPT-OSS interleaved weight adapter) kept inside its **Model Family** package via subclassing or typed `Protocol` injection slots (`gate_override`, `attn_op_override`, `Stack Hooks`, `Context Extra`, private `HFWeightAdapter`) rather than added as boolean flags or global `@register` string dicts across shared `router/` or `xtuner/v1/ops/` files. Model-private ops under `xtuner/v1/model/<family>/ops/` promote to shared `xtuner/v1/ops/` only when reused by a second **Model Family**; reusable MoE primitives promoted to shared layers (e.g., `router_weight_in_activation` in shared Dispatchers) must use fixed non-optional TypedDict fields, backend-opaque single-sort permutation, and end-to-end differentiable collective communication.
_Avoid_: Ad-hoc cross-cutting boolean flags, global `@register` string dicts, single-model files in `xtuner/v1/ops/`, or multi-pass sort hacks in shared `dispatcher/`, `router/`, or `ops/`

### Onboarding & Verification

**HF Weight Adapter**:
A declarative weight- and config-boundary Anti-Corruption Layer (`StandardHFWeightAdapter` / `HFWeightAdapter`) capturing expert storage layouts (`PER_EXPERT_SPLIT`, `STACKED_3D_OUT_IN`, `STACKED_3D_IN_OUT`), parameterized `expert_proj_names` / `is_gated` / per-layer `n_routed_experts`, `MTPKeyRule` (including `direct_mtp_stages` and heterogeneous `mtp_n_routed_experts`), and prefix/literal rewrites, paired with `CheckpointIO`'s `WeightDequantizer` and Day-0 `config.json` export-alignment (`export_hf_config_dict` + `patch_hf_config_for_export`) across `from_hf`, `save_hf`, and RL `WeightIterator`.
_Avoid_: Copy-pasting 60–120 lines of ad-hoc regex and transpose/reshape code per model

**Model Conformance Suite**:
A read-only core verification engine (`xtuner/_testing/model_conformance.py`, paired with core mechanism tests in `tests/{ops/core,module/core,model/core,model/hf}/`) driven by a per-model Test Anti-Corruption Layer (`ModelConformanceSpec` under `tests/model/<family>/test_conformance.py`, ensuring new models modify 0 lines of core test logic). Enforces mandatory mounted-disk CI (`hf_checkpoint_env_var` pointing to real shared-storage HF checkpoints with verified `.safetensors` shards on disk — missing mounts, env vars, or shards fail fast with `RuntimeError`/`FileNotFoundError`, and `pytest.skip`/`skipif` is strictly banned) across a two-stage transitive Gold chain with hard-locked tolerances: first anchoring XTuner's baseline to external HuggingFace truth via three scale-agnostic gates (`M1` independent `from_hf -> save_hf` byte-equal `0.0` round-trip + single-pass `ExportedWeightReport` `config.json` alignment + RL `WeightIterator` bucket parity; `M2` real-weight Reduced-Layer HF Twin loaded independently on both sides from official `.safetensors` shards under `XTUNER_HF_IMPL`, proving non-zero VLM media gradient `pixel_values.grad.norm() > 0` and checking `logits`, `loss`, and `dL/d(inputs_embeds|pixel_values)` within locked `FP32 1e-5 / BF16 1e-2` tolerances; `M3` FSDP2 + production-kernel multi-sample `loss`/`logits` and key first/last/expert/FP32 parameter gradient L2 parity vs HF), then transitively validating internal optimization switches (`SP`, `EP`/Domino/`dp2ep`, AC/Selective AC, `torch.compile`, post-3B DCP round-trip; any waiver requires a human-audited `D*` reason).
_Avoid_: Modifying `xtuner/_testing/` or `tests/{ops/core,module/core,model/core,model/hf}/` when adding a model, feeding XTuner's in-memory tensors into the HF reference, vacuous zero-norm media gradients, diskless CI fallbacks, `pytest.skip`/`skipif` on core gates, or per-model `atol` overrides

**Op Conformance Suite**:
A reusable operator gate suite (`OpConformanceSuite` + `OpConformanceSpec`) that mandatory-anchors each operator's `oracle_op()` to external truth (`O1`: official HF submodule bitwise parity or `float64` mathematical reference, evaluated under `O2` `50x~100x` massive-activation outlier channels and ragged packed document tails, plus optional `O3` RL inference-engine kernel parity) before checking candidate-vs-Oracle fwd/bwd, packed zero-leakage, `fullgraph=True` compile, AC, determinism, missing-dep fallback, and `SP=2 == SP=1` parity.
_Avoid_: Self-referential `AccelOp == TorchOracle` checks where `TorchOracle` itself is unanchored to HF or FP64 truth, or testing kernels exclusively on unit-variance `torch.randn`

### Dataflow & Cross-Layer State

**Sequence Context**:
The single-source-of-truth batch and SP-metadata carrier (plain `__dict__` non-`@dataclass` class so FSDP2 skips `dataclasses.replace` while `sp_batch_broadcast.py` `vars()` works) whose top-level multimodal fields (`pixel_values`, `image_grid_thw`, `pixel_values_videos`, `video_grid_thw`, `mm_token_type_ids`, `num_img_tokens`) follow frozen semantics (`ModalityId`: `0=TEXT, 1=IMAGE, 2=VIDEO, 3=AUDIO`) while propagating SP metadata and `extras` uniformly across `.to()`, `.split()`, `.copy()`, and `.data`.
_Avoid_: Per-model top-level fields on `SequenceContext`, redefining `mm_token_type_ids` enum values

**Context Extra**:
A typed, model-private payload stored in `SequenceContext.extras` that implements `to(device)`, `split_sp(...)`, `cat(...)`, and `to_broadcast_payload() / from_broadcast_payload()` so `SequenceContext` and `sp_batch_broadcast.py` manage its lifecycle and zero-copy NCCL tensor broadcast generically without model-specific branches.
_Avoid_: Model-specific `if` branches in `sequence_context.py`, ad-hoc instance attributes (`self.images`)

**Stack Hooks**:
A declarative cross-layer dataflow adapter (`before_stack`, `layer_schedule`, `build_layer_ctx`, `offload_tensors_for_layer`, `after_layer`, `after_stack`) plugged into **Transformer Backbone** to express DeepStack injection, DSA/CSA² cross-layer sharing, mHC stream expand/collapse, Engram precomputation, and future Looped schedules without overriding `_forward` or `_call_decoder_layer`; per-layer inputs travel as a single explicit `layer_ctx` object and per-layer outputs return a PyTree-native `LayerForwardOutput(NamedTuple)`, while `offload_tensors_for_layer` only returns a cross-layer **Dynamic Carry** tensor at its last consumer layer (due to in-place `storage().resize_(0)`).
_Avoid_: Copying `_forward` per model, overriding `_call_decoder_layer` with custom TypedDicts

**Static Stack Meta**:
Non-differentiable per-forward metadata precomputed once in `before_stack` (e.g., aligned row layout, CPU document spans, `DeviceMesh`, Engram hash IDs, DeepStack embed list) that never enters activation-checkpointing pytree tensor children.
_Avoid_: Mixing static metadata into checkpointed pytree state

**Dynamic Carry**:
The minimal tensor-only state produced by one decoder layer and consumed by downstream layers (e.g., DSA `topk_ids`, CSA² `compressed_kv`), cleanly separated from **Static Stack Meta** for pytree checkpointing and per-layer offload.
_Avoid_: 15-field god state objects (`CSA2State`)

### Pluggable Execution Infrastructure

**MoE Runtime**:
A model-scoped, optional runtime component attached to a **Transformer Backbone** whenever the model contains MoE layers; it owns EP/ETP/dp2ep mesh topology, `EPExecutionRuntime` lifecycle (MoonEP/UltraEP), auxiliary-loss accumulation, and router-bias state.
_Avoid_: Hardcoded MoE inheritance logic

**EP Execution Runtime**:
The backend-specific dynamic EP workspace (such as MoonEP VMM landing or UltraEP hot-expert replicas) managed through four lifecycle boundaries: build, pre-FSDP validation, post-FSDP installation in layer execution order, and coordinated teardown (`close`).
_Avoid_: Global EP singleton, ad-hoc dispatcher hook

**Checkpoint IO**:
The `LoadSpec`-backed Shared HuggingFace Anti-Corruption service (`xtuner/v1/model/hf/checkpoint_io.py`) injected into a **Model Facade** via `CheckpointService`; owns `StandardHFWeightAdapter`, `HeadConfig`, `hf_key_mapping`, Day-0 `raw_hf_config`, construction-time per-slice bijection & checkpoint-index validation, single-pass `ExportedWeightReport` per-scope `quantization_config` cleanup, HF safetensors load/save, and RL rollout weight streaming (IPC / NCCL / `checkpoint_engine`) independently of `model/core` forward math.
_Avoid_: Inline model I/O helpers, global `.endswith(".scale")` heuristics, or engine-specific string-prefix hacks

**FSDP Topology**:
The sharding, prefetch, and gradient-reduction strategy applied to a **Model Facade**, covering both legacy `(fsdp, ep)` and decoupled `dp2ep` (`(replicate, efsdp, ep)`) two-level sharding where routed-expert `MoEBlock` units shard on `expert_fsdp_mesh` inside outer layer FSDP units.
_Avoid_: Per-model hand-rolled FSDP loops

## Relationships

- Every trainable or weight-syncable model (and every sub-tower inside a compose VLM) exposes a **Model Facade**
- A **Transformer Backbone** implements a **Model Facade** and attaches zero or one **MoE Runtime**
- A **MoE Runtime** owns zero or one **EP Execution Runtime** and discovers expert units by capability/component (`MoEBlock`), not by layer class inheritance
- **FSDP Topology** coordinates with **MoE Runtime** for `dp2ep` two-level sharding, `set_requires_gradient_sync` per unit, and post-FSDP installation
- **Checkpoint IO** derives sharded load/save and RL weight-sync plans from `LoadSpec` and **FSDP Topology** (`fsdp_mesh` / `expert_fsdp_mesh`)
- A **Standard Decoder Layer** composes one `Attention`, two **Residual Connectors**, and one `self.mlp` (`DenseMLP` or **MoE FFN**); a **Custom Frontier Layer** composes the same building blocks directly without inheriting **Standard Decoder Layer**
- Every **MoE FFN** owns one `MoEBlock` (`mlp.experts`), which **MoE Runtime** and **FSDP Topology** discover by component identity (`isinstance(m, MoEBlock)`) regardless of layer class
- A **Sequence Context** carries standard sequence/media tensors and zero or more **Context Extras** into a **Transformer Backbone**
- A **Transformer Backbone** drives cross-layer dataflow through zero or one **Stack Hooks** adapter, keeping non-differentiable **Static Stack Meta** out of activation-checkpoint pytrees while threading only minimal tensors through **Dynamic Carry**
- A **Compose Model** declares **Tower Specs**, prioritizes pre-merged `inputs_embeds` in **Transformer Backbone** while preserving `input_ids`, and delegates vision SP to a **Vision SP Sharder**
- Each VLM data pipeline pairs the shared `pack_vl_instances` skeleton with a model-specific **Media Pack Adapter**
- Three top-level packages (`xtuner/v1/{ops,module,model}/`) enforce a strict 7-rank subpath unidirectional DAG: `ops/{base,comm,tensor_parallel}(1) < ops/**(2) < module/{linear,grouped_linear,rms_norm,head,dispatcher,decoder_layer,rope/protocol}(3) < module/**(4) < model/core/**(5) < model/hf/**(6) < model/{registry,__init__,<family>/**}(7)`. Ranks 1/2/3/5 enforce zero `transformers`/`safetensors`/`model.hf` imports; `xtuner.v1.model.core`, `xtuner.v1.model`, and `xtuner.v1.model.registry` all cold-start with zero HF imports; read-only core zones and mirrored test trees (`xtuner/_testing/`, `tests/{ops/core,module/core,model/core,model/hf}/`) are locked by `.dev_scripts/check_model_boundaries.py` with 100% IDE-clickable static imports and `match` resolvers (see [ADR-0005](docs/adr/0005-three-package-consolidation.md)). Onboarding a new model touches only `{xtuner/v1/model/<family>/**, tests/model/<family>/**, xtuner/v1/model/registry.py}` (while `xtuner/v1/model/__init__.py` preserves frozen lazy re-exports of existing released models for external script compatibility)
- Every **Model Family** supplies an **HF Weight Adapter** (composing `StandardHFWeightAdapter` where possible) and validates against the **Model Conformance Suite**

## Example dialogue

> **Dev:** "We're onboarding a new hybrid MoE model with custom residuals, and we want MoonEP, UltraEP, and `dp2ep` to work on it. Should we subclass `MoE` and copy `build_layers`?"
> **Domain expert:** "No — use the **Transformer Backbone** with a **MoE Runtime** attached. As long as your custom layers expose their `MoEBlock` units through the shared capability contract, **FSDP Topology** (`dp2ep`), **EP Execution Runtime** (MoonEP/UltraEP), and **Checkpoint IO** (HF + RL weight sync) all work without copying backbone code."

## Flagged ambiguities

- "MoE model" was used to mean both a separate `MoE` inheritance tree and any model containing MoE layers — resolved: Dense and MoE share one **Transformer Backbone**, and MoE behavior lives in an attached **MoE Runtime**.
- "Model-scoped EP runtime" appeared independently in MoonEP (`#2056`), UltraEP (`#2050`), and `dp2ep` (`#2093`) — resolved: `EPExecutionRuntime` is nested inside **MoE Runtime** and coordinated with **FSDP Topology**.
- "MoE layer" conflated layer topology (norm/attention/residual) with distributed MoE execution (dispatcher/Domino/MoonEP/UltraEP) — resolved: distributed MoE execution lives in **MoE FFN** (`layer.mlp`), while layer topology lives in **Standard Decoder Layer** or a **Custom Frontier Layer**.
- "Residual parameters" were previously registered directly onto parent layers (`hc_attn_fn` on layer) — resolved: each **Residual Connector** is a self-contained `nn.Module` owning its own parameters and `fp32_param_names`.
- "`mm_token_type_ids`" was overloaded by DeepSeek-V4.1 with 5-state image boundary IDs (`2=IMAGE`) conflicting with GLM-5.3 (`2=VIDEO`) — resolved: top-level `mm_token_type_ids` is frozen to `ModalityId` (`0=TEXT, 1=IMAGE, 2=VIDEO, 3=AUDIO`), and model-specific token markers live in a **Context Extra**.
- "Cross-layer state" conflated static per-forward metadata with differentiable cross-layer tensors — resolved: split into **Static Stack Meta** and **Dynamic Carry** threaded through **Stack Hooks**.
- "Passing `inputs_embeds` to language model" previously required setting `input_ids=None` (forcing DeepSeek-V4.1's `self.images` hack) — resolved: **Transformer Backbone** prioritizes `inputs_embeds` while preserving `input_ids` intact for downstream consumers (Engram, CSA²).
- "Putting a new model's feature into shared `module/` or `ops/`" previously leaked single-model flags (`vision_bias`, `dequantize_released_weight`) and 3×-sort `router_weight_in_activation` hacks across 8+ shared files — resolved: keep `vision_bias` and `dequantize_released_weight` as **Model-Private Extensions** inside their **Model Family** package; promote `router_weight_in_activation` as a clean first-class shared Dispatcher + `MoEBlock` capability with fixed non-optional `PostDispatchResult.permuted_weights: Tensor | None`, single-sort permutation, and differentiable `topk_weights` across dispatchers.
