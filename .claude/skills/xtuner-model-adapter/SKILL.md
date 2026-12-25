---
name: xtuner-model-adapter
description: End-to-end LLM/VLM model adaptation and self-verification workflow for XTuner. Use when adapting a new model or auditing chat-template and multimodal data-pipeline regressions; drives AI self-verification via an L0 behavioral contract (ModelAdapterSpec + policy.yaml), deterministic gates (official parity, 6 universal VLM invariants, static AST checks), and auto-generated 3-color (gray/red/yellow) Mermaid Statecharts so human review focuses only on red-path closure and explicit policy overrides.
---

# XTuner Model Adapter (AI-Driven Self-Verification Loop)

## Core Principles

The most dangerous bugs in a training framework (**wrong loss mask, silent sample drops, post-shift `IMAGE_END` loss, media/placeholder misalignment, stale cache-hash hits**) often **finish training without raising an error**, wasting GPU hours and corrupting checkpoints.

This skill complements `add-chat-template` by closing the full data-pipeline loop with **L0 contract-first + deterministic self-fixing gates**:

1. **Define correctness (L0) before coding**: Lock the official Hugging Face repo, immutable commit, and authoritative entry point first, then draft `ModelAdapterSpec` and `policy.yaml`. Without an explicit L0 contract, an agent can efficiently implement the wrong spec and write tests that pass against it.
2. **AI fixes all red nodes; humans only decide yellow nodes**: Any non-whitelisted parity mismatch, exception, or invariant violation (**red**) must be fixed by the agent until zero remain. Only deliberate training-side policy divergences from official inference (**yellow**, typically 2–4 items) are surfaced for human sign-off.
3. **Humans own semantics; scripts own facts and diagrams**: Never hand-draw Statecharts that drift from code. Always generate the 3-color Mermaid Statechart from real verification trace JSON via `scripts/render_statechart.py`.

---

## 5-Step Execution Loop

### Step 1: Lock Official Reference & Draft `ModelAdapterSpec` (AI)
1. Record the official HF repo, 40-char commit SHA, and **authoritative oracle** (note: `encoding/encoding.py` and `chat_template.jinja` can differ on literal special-token isolation and parameter aliases—pin which one is authoritative).
2. Copy `.claude/skills/xtuner-model-adapter/templates/model_adapter_spec.yaml` and fill in the 3 contract sections (chat/thinking, vision/token types, cache hash & collator dirty-sample policy) as the single source of truth.
3. Copy `.claude/skills/xtuner-model-adapter/templates/policy.yaml`, starting with global team defaults only (e.g., warn-and-drop dirty samples in shared collator, reject non-standard Jinja aliases) and 100% official parity everywhere else.

### Step 2: Implement Minimal, Localized Changes (AI)
1. **Follow `add-chat-template`** for message rendering and loss-mask alignment.
2. **Isolate model-specific token-type semantics**: Keep distinct visual token-type fields physically separate (e.g. `mm_token_type_ids` vs `token_types`) rather than overloading a shared field with implicit offsets.
3. **Single-pass normalized message view**: Media collection (`_collect_media`) and prompt rendering must consume the same normalized/reordered message list to eliminate two-pass parsing drift.
4. **Prevent anti-pattern contagion**: Do not add model-name string branches inside shared `collator.py` / `base_mllm_tokenize_fn.py`, and do not leave disclaimer workaround comments (`# fallback for now`). Keep protocol-traceability comments citing official file/line numbers.

### Step 3: Run 3 Deterministic CPU Gates (AI)
1. **Official Parity Runner**: Run official oracle vs XTuner across standard and boundary cases (`thinking`/`chat`, `reasoning_effort`, `drop_thinking`, `tools`, literal special tokens, grounding tokens, bare image placeholders, consecutive same-role turns, `content_blocks=None`, etc.) and emit structured `trace.json` (`stages` + `events` with `outcome: normal | violation | policy`).
2. **6 Universal VLM Invariants** (verify on every new VLM):
   - **Cache ↔ Runtime equivalence**: Cached `num_tokens`, image placeholder count, and truncation length match runtime exactly.
   - **Media count conservation**: `len(image_spans) == count(image_token_id_runs) == image count in pixel_values` (including after `sft_cutoff`); reject `pixel_values` without matching grid/placeholders.
   - **Strict bidirectional length equality**: For non-empty samples, `len(input_ids) == len(labels) == len(token_types)`; `sft_cutoff == 0` must be filtered out rather than emitting an empty `DataItem`.
   - **Strict supervision boundaries**: Non-assistant turns, visual token spans, `mask=0` / `loss=False`, and stripped historical thinking turns must have `labels == -100`.
   - **Packing / SP reversibility & post-shift integrity**: `cat` → `split` preserves per-rank slices without mutating inputs; `token_types` survives `copy`/`to`; verify post-shift (`[:, :-1]`) image start/end delimiter integrity.
   - **Cache-hash sensitivity**: Changing any knob that affects length or supervision must change `cache_hash`.
3. **Static Gate**: Run on all modified Python files:
   ```bash
   python3 .claude/skills/xtuner-model-adapter/scripts/static_gate.py <changed_files...>
   ```

### Step 4: Self-Fix Until Zero Red Nodes & Run Mutation Check (AI)
- If parity, invariants, or `static_gate.py` report any red `violation`, fix root cause and re-run until `violation == 0`.
- Run a quick **Mutation Testing** sanity check (deliberately inject at least 3 synthetic bugs in a scratch run—e.g. encoding literal `<think>` as a control token, reusing a stale cache hash after flipping a default, or unmasking a visual token label—and confirm the test suite catches 100% of them).

### Step 5: Auto-Render Statechart & Surface Only Yellow Policy Choices (Human ~5 min)
1. Generate the 3-color Mermaid Statechart from `trace.json` (use `--fail-on-violation` to enforce zero red nodes):
   ```bash
   python3 .claude/skills/xtuner-model-adapter/scripts/render_statechart.py trace.json --out statechart.mmd --fail-on-violation
   ```
2. Present only the 2–4 **yellow policy choices** (e.g., default `reasoning_effort`, default VL `drop_thinking`, missing `image_wh` cache policy) for human decision, record them in `policy.yaml`, and attach the rendered Mermaid Statechart + `policy.yaml` summary to the PR description.

---

## Bundled Assets

- `.claude/skills/xtuner-model-adapter/templates/model_adapter_spec.yaml`: Single-source-of-truth adapter specification template.
- `.claude/skills/xtuner-model-adapter/templates/policy.yaml`: Explicit training-side policy override whitelist (yellow nodes).
- `.claude/skills/xtuner-model-adapter/scripts/render_statechart.py`: Generates 3-color (gray/red/yellow) Mermaid Statecharts from verification trace JSON.
- `.claude/skills/xtuner-model-adapter/scripts/static_gate.py`: Lightweight static gate for shared-module model branching, unilateral `shape[1] < len(...)` checks, and workaround comments.
