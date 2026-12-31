---
name: xtuner-model-adapter
description: End-to-end LLM/VLM model adaptation and self-verification workflow for XTuner. Use when adapting a new model or auditing chat-template and multimodal data-pipeline regressions; drives AI self-verification via an L0 behavioral contract (ModelAdapterSpec + policy.yaml), official snapshot discovery, 20-class parity cases + 6 universal VLM invariants, AST static gate, and policy-verified 3-color (gray/red/yellow) Mermaid Statecharts.
---

# XTuner Model Adapter (AI-Driven Self-Verification Loop)

## Core Principles

The most dangerous bugs in a training framework (**wrong loss mask, silent sample drops, post-shift `IMAGE_END` loss, media/placeholder misalignment, stale cache-hash hits**) often **finish training without raising an error**, wasting GPU hours and corrupting checkpoints.

This skill complements `add-chat-template` by closing the full data-pipeline loop with **L0 contract-first + deterministic self-fixing gates**:

1. **Define correctness (L0) before coding**: Lock the official Hugging Face repo, immutable commit, and **authority matrix** (`encoding.py` vs `chat_template.jinja` vs `image_processor.py`) via `scripts/discover_official_ref.py`, then draft a neutral `ModelAdapterSpec` and `policy.yaml`.
2. **Strict 3-state outcome lifecycle** (no silent downgrading of bugs to yellow):
   - `violation` (**red**): protocol bug, invariant failure, or unapproved divergence → **AI must fix until zero remain** (in `adapt` mode) or report `AUDIT_FAILED_WITH_N_VIOLATIONS` (in `audit` mode).
   - `policy_candidate` (**yellow-pending**): deliberate training-side divergence proposed by AI, not yet human-approved → **fails `--fail-on-violation`** until approved.
   - `policy_approved` (**yellow-approved**): human-approved entry with `status: approved`, owner, date, and reason in `policy.yaml` → **passes gate** when verified by `render_statechart.py --policy`.
3. **Humans own semantics; scripts own facts and diagrams**: Never hand-draw Statecharts. Generate 3-color Mermaid Statecharts directly from `trace.json` via `scripts/render_statechart.py`.

## Operating Modes

- **`adapt` mode (default)**: Runs Steps 1–5 including automatic self-fix loop in Step 4 until `violation == 0`.
- **`audit` mode (read-only / PR review)**: Runs Steps 1, 3, 4 (mutation check only, zero repo edits), and 5; write temporary artifacts (`official_ref.json`, `trace.json`, `statechart.mmd`) under `/tmp` or a scratch directory outside the repo, and exit with exact violation count.

> **Path note**: Let `<SKILL_DIR>` be `.claude/skills/xtuner-model-adapter` (inside XTuner repo) or `~/.agents/skills/xtuner-model-adapter` (globally installed).

---

## 5-Step Execution Loop

### Step 1: Discover Official Reference & Draft `ModelAdapterSpec` (AI)
1. Run the snapshot scanner (handles HF symlink blobs automatically):
   ```bash
   python3 <SKILL_DIR>/scripts/discover_official_ref.py <official_snapshot_dir> --out /tmp/official_ref.json
   ```
   Inspect its output: `config.json` vision/special-token constants, all `tokenizer.json` `added_tokens` grouped into `{control, grounding, task, image, other}`, and every `encoding/tests/` golden fixture.
2. Copy `.claude/skills/xtuner-model-adapter/templates/model_adapter_spec.yaml` (neutral `<TBD>` template—do not copy another model's defaults). Fill:
   - `entry_points`: record the **unified config entry** (e.g. `DeepseekV41VLTokenizeFnConfig(model_path=..., ...)` handling both text-only and image samples) plus any secondary text/RL/TokenStats entry points.
   - `authority_matrix`: explicitly arbitrate conflicts between `encoding.py`, `chat_template.jinja`, and `image_processor.py` across `prompt_layout`, `literal_tokenization`, `defaults`, `aliases`, and `vision_expansion`.
3. Copy `.claude/skills/xtuner-model-adapter/templates/policy.yaml` with `status: approved` only for pre-approved team defaults; mark any new model-specific divergence as `status: pending`.

### Step 2: Implement Minimal, Localized Changes (`adapt` mode only)
1. Follow `add-chat-template` for message rendering and loss-mask alignment.
2. **Isolate model-specific token-type semantics**: Keep distinct visual token-type fields physically separate (e.g. `V41ImageMarkersExtra` / `token_types` vs `mm_token_type_ids`) instead of overloading a shared field with implicit offsets.
3. **Single-pass normalized message view**: Media collection (`_collect_media`) and prompt rendering must consume the exact same normalized/reordered message list (`ordered_messages` + `iter_content_parts`), never a `@cached_property` on a mutable Pydantic model.
4. **Prevent anti-pattern contagion**: Do not add model-name string branches in shared `collator.py` / `base_mllm_tokenize_fn.py` / `openai.py` / `token_stats.py`; never use `msg.get("content_blocks", fallback)` without `is None` handling; never leave temporary workaround comments.

### Step 3: Run 3 Deterministic CPU Gates (AI)
1. **Official Golden Fixtures + 20-Class Boundary Parity**:
   - Replay **every** official fixture discovered in Step 1 (`encoding/tests/test_input_*.json`, `test_encoding.py` semantics).
   - Cover all 20 high-signal boundary classes in `.claude/skills/xtuner-model-adapter/templates/parity_cases.yaml` through the **unified config entry** (both text-only and image samples) AND cross-check entry consistency (`VL entry ↔ Text entry ↔ TokenStats ↔ from_sample/render`).
   - Include: literal special-token default, assistant grounding exemption, bare image placeholder refusal in literal mode, `literal_tokens` padding/truncation isolation & vocab-addition refresh, `drop_thinking=True` stripped historical turn `-100`, tool-only user turn not resetting `last_user`, terminal id-less parallel tool calls, consecutive user & consecutive assistant (`wo_eos=True`), `mask=0`, `response_format`, `task` tokens, empty `reasoning_content=""`, Jinja/`msg["thinking"]` alias refusal, `content_blocks=None`, 4 official shorthand image blocks, `system`/`assistant` images + `sft_cutoff` image trim, and read-error redaction of base64/presigned URLs.
2. **6 Universal VLM Invariants** (test both positive AND negative cases):
   - **Cache ↔ Runtime equivalence**: Cached `num_tokens`, image placeholder count, and truncation length match runtime exactly.
   - **Bidirectional media count conservation**: `len(image_spans) == count(image_start..image_end) == image count from image_grid_thw` (after `sft_cutoff` too); collator `is_valid_item` must reject (a) `pixel_values` without grid/placeholders, (b) grid/placeholders without `pixel_values`, and (c) real image IDs whose `token_types` are all `TEXT`.
   - **Strict bidirectional length equality & `sft_cutoff == 0` into real collator**: Non-empty samples satisfy `len(input_ids) == len(labels) == len(token_types)`; `sft_cutoff == 0` must be filtered or rejected before collator (verify feeding `sft_cutoff == 0` into the real collator never crashes).
   - **Strict supervision boundaries**: Non-assistant turns, visual token spans, `mask=0`, `loss=False`, and stripped historical thinking turns have `labels == -100`.
   - **Packing / SP reversibility & post-shift integrity**: `cat` → `split` preserves per-rank slices without mutating inputs; `token_types` / `ContextExtra` survives `copy`/`to`; verify post-shift (`[:, :-1]`) image start/end delimiter integrity.
   - **Cache-hash sensitivity & collision check**: Changing any knob affecting length or supervision (including `drop_thinking` and `only_last_assistant_loss`) changes `cache_hash`; `None` vs `"None"` must not collide.
3. **AST Static Gate**: Run on all modified/audited Python files:
   ```bash
   python3 <SKILL_DIR>/scripts/static_gate.py <changed_files...>
   ```

### Step 4: Self-Fix Loop & Mutation Check (AI)
- In `adapt` mode, fix every red `violation` and re-run Step 3 until `violation == 0`.
- Run **Mutation Testing** (deliberately inject at least 4 synthetic bugs in a scratch run—e.g. encoding literal `<think>` as a control token, stripping a grounding token ID, reusing a stale cache hash, unmasking a visual token label, or passing `content_blocks=None`—and verify 100% are caught).

### Step 5: Policy-Verified Statechart & Human Sign-Off (Human ~5 min)
1. Render the 3-color Mermaid Statechart from `trace.json` with strict `policy.yaml` cross-checking:
   ```bash
   python3 <SKILL_DIR>/scripts/render_statechart.py \
     /tmp/trace.json --policy /tmp/policy.yaml --out /tmp/statechart.mmd --fail-on-violation
   ```
   Any `policy_approved` node whose `policy_id` is missing or not `status: approved` in `policy.yaml` is automatically escalated to red (`violation`).
2. Surface only the 2–4 `policy_candidate` choices for human decision. Once approved in `policy.yaml`, re-run Step 5 to confirm exit code 0 and attach the Mermaid Statechart + `policy.yaml` summary to the PR description.

---

## Bundled Assets

- `templates/model_adapter_spec.yaml`: Neutral `<TBD>` single-source-of-truth spec with `entry_points` & `authority_matrix`.
- `templates/policy.yaml`: Explicit `approved` / `pending` policy whitelist verified by `render_statechart.py`.
- `templates/parity_cases.yaml`: 20-class high-signal boundary checklist for LLM/VLM parity & invariants.
- `scripts/discover_official_ref.py`: Scans HF snapshot symlinks for `config.json`, grouped `added_tokens`, and golden fixtures.
- `scripts/static_gate.py`: AST + `tokenize` static gate (`content_blocks=None` trap, unversioned `@lru_cache`, unilateral length checks, shared-module model branches, workaround comments).
- `scripts/render_statechart.py`: Policy-verified 3-color Mermaid Statechart renderer with stable case IDs, per-stage pass/fail counts, and safe Feishu Mermaid escaping.
