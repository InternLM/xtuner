# Framework anchors: where to inspect and probe

_Last verified against commit `cdd90e24`; re-verify symbols and call orders whenever the branch moves._

Start with **shared framework code** for data collation, sequence context, loss normalization,
gradient-norm accounting, optimizer/scheduler order and logging, then trace the active model's overrides.
These entry points may move or be bypassed by a different recipe, model or revision; confirm the actual
call path in both current checkouts before choosing a measurement boundary.

Entries name **symbols and search terms, not line numbers**. If a symbol is gone, search from the call
site in the active recipe/engine instead of guessing a sibling name; a same-package sibling can have a
different signature. These anchors locate measurement points; they do not assert that the two sides are
numerically equivalent.

## XTuner (this repository)

| Question | Entry point | What to check there |
|---|---|---|
| How is a batch collated; are labels shifted here? | `xtuner/v1/datasets/collator.py::sft_llm_collator` | Label shift/masking, packing and padding; a replay adapter must not shift pre-shifted labels again |
| How are document boundaries and positions represented? | `xtuner/v1/data_proto/sequence_context.py::SequenceContext` | Token counts, cumulative sequence lengths, padding accounting, position resets; reconstruct these fields when replaying packs |
| How is the loss normalized? | `xtuner/v1/loss/ce_loss.py::CELossConfig` | Reduction mode, chunking, the token-count denominator across microbatch/DP/CP, auxiliary terms. When cross-checking the other framework's fused/chunked CE, also compare the hidden-state gradient accumulation precision, not only the forward options |
| What is the per-update order? | `xtuner/v1/train/trainer.py::Trainer.fit` drives `train_step` → `clip_grad_norm` → `step_optimizer` → logging → `scheduler.step`; the per-step pieces live in `xtuner/v1/engine/train_engine.py::TrainEngine` | Verify order and `_log_step`'s value source: it currently logs `get_last_lr()[0]`, not every parameter group's lr or optimizer-internal multiplier. Check actual per-group updates and skipped steps; a logged step is not necessarily an applied update |
| Where does global pre-clip grad norm come from? | `TrainEngine.clip_grad_norm` calls `model.scale_and_reduce_grad` (backbone/MoE override in `xtuner/v1/model/core/backbone.py` + `xtuner/v1/model/core/moe_runtime.py`), then `model.cal_grad_norm`; shared helpers are in `xtuner/v1/utils/grad_norm.py` and `xtuner/v1/utils/dtensor.py` | The current MoE path normalizes expert gradients and reduces replicated gradients; this is not a generic AMP loss-scaler unscale. Verify any active scaler separately, plus mesh/placement, dtype and population; a sub-mesh is insufficient only when required contributions lie outside it and no other synchronization supplies them |
| Where can a probe read gradients? | `xtuner/v1/profiler/prober.py::BaseProber` / `ProberList`, enabled by `setup_prober_list` in `xtuner/v1/profiler/prober_utils.py` | The current engine runs `before_clip_grad_norm` before scale/reduce; `after_clip_grad_norm` sees possibly clipped gradients but receives the pre-clip norm. Capture comparable tensors after required scaling/reduction and before clipping, instrumenting that boundary if needed; never repeat scale/reduce merely to probe |
| Which modules do probes cover? | `register_prober_list` in `prober_utils.py` and `ProberList.setup` | Forward wrappers cover only listed module types; check new-model coverage. Probers use class-name lists plus `profile_step`, and wrapping resets the dynamo cache |
| What does a working probe look like? | `tests/profiler/test_prober.py` | Existing setup and dump conventions; prefer them over a new instrumentation scheme |

## AutoModel (NVIDIA NeMo Automodel)

Paths are relative to that repository's checkout; verify them in the revision actually being run.

| Question | Entry point | What to check there |
|---|---|---|
| What is the per-update order? | `nemo_automodel/recipes/llm/train_ft.py` | The step calls `scale_grads_and_clip_grad_norm(...)`, then `opt.step()`, then `scheduler.step(1)`; logging uses `self.step_scheduler.step`. Derive the logged step/lr phase from this order rather than assuming both frameworks print the same phase |
| Where are gradient scaling, norm and clipping done? | `nemo_automodel/components/training/utils.py::scale_grads_and_clip_grad_norm` | Population, dtype, distributed reduction and clip timing; this is the reference for any extra per-group decomposition |
| How is the loss computed and normalized? | `nemo_automodel/components/loss/linear_ce_base.py::LinearCrossEntropy` and `nemo_automodel/components/loss/linear_ce.py` | Selected implementation and its options (for example the `cce_opts` dict passed to `linear_cross_entropy`). Copy the call-site import before inspecting a third-party signature, and confirm an option is both accepted and effective |
| How is the global supervised-token count obtained? | `nemo_automodel/components/loss/utils.py::_count_label_tokens` and the recipe's `num_label_tokens` all-reduce | The denominator used for global token-mean loss, including DP reduction and empty-supervision handling |
| How are batches and packed documents formed? | `nemo_automodel/components/datasets/loader.py::CollatorConfig` and the dataset actually configured | Label shift/masking and packed-row fields such as per-document `seq_lens`; the exact fields depend on the selected dataset, so read the configured one |
| Is there model- or objective-specific gradient scaling? | Search the active recipe for aux-loss scaling, e.g. `_set_moe_aux_loss_backward_scale` (defined in `recipes/base_recipe.py`; called from LLM `train_ft.py` and the VLM/diffusion recipes) | Scaling applied before backward changes gradients without changing the logged loss; include it in the contract |

## Extend the index for a new model

1. Locate the model registration and forward path in each checkout. On the XTuner side start from
   `xtuner/v1/model/registry.py::get_model_config_from_hf` if used by the active recipe, then the dispatched
   config's `from_hf`; nested `text_config` handling is model-specific, not supported for every compose
   checkpoint. Note overrides of loss, sequence context, auxiliary losses or gradient scaling; the shared
   anchors do not cover them.
2. Check probe coverage before relying on it: engine-level gradient hooks usually still fire, while
   forward hooks driven by a module-type list may silently skip new module classes. Record which
   boundaries were actually observed.
3. Add the newly confirmed symbols to your run notes with their revision. Promote a generally useful,
   verified entry back into this table; keep one-off model details in the case notes instead.
4. If an expected hook does not exist on the other framework, instrument the equivalent boundary and
   verify that the instrumentation itself does not change accumulation, synchronization or timing.
5. If version drift is a plausible cause, consider a **verified same-framework version anchor** within
   the approved budget, not necessarily the newest revision; establish its agreement with the reference
   at the declared evidence level and control inputs, state, effective config and non-tested environment.
   Similar scalar gaps only prioritize a version-diff investigation: inspect the affected functions or
   gradient groups as appropriate, then test a candidate with a one-variable change; neither the gaps nor
   a newer version alone identify the cause.
