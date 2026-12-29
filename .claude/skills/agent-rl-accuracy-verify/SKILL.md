---
name: agent-rl-accuracy-verify
description: Verify that a change to XTuner does not regress Agent RL contracts, live weight-update seams, or end-to-end training accuracy across SessionServer, RolloutTraceStore, TrialAgentLoop, and plugins/mini_agent. Runs fast in-repo contract and seam checks first, and delegates optional long-horizon 8-GPU Qwen3.5-9B + Claude Code + SWE-rebench training and SWE-bench Verified offline evaluation to a versioned external task suite. Use when validating Agent RL PRs, SessionServer/TraceStore/mini_agent changes, or end-to-end Agent RL precision before merging.
---

# Agent RL Accuracy Verification

Verify Agent RL changes along the cheapest failing boundary first: in-repo contract tests (0 GPU, <2 min), live train-rollout seam verification (GPU, minutes), and—only when needed—optional long-horizon 8-GPU training + offline evaluation via an external task suite (Qwen3.5-9B + Claude Code + SWE-rebench / SWE-bench Verified 490).

Before launching any GPU or external sandbox job, present an experiment card (目标 / 判读标准 / 最小规模 / 前置条件) and wait for confirmation.

## Scope & Tier Selection

Match verification depth to the code surface changed; do not jump straight to a 10+ hour 8-GPU run for a narrow contract fix:

| Change scope | Required tier | Expected cost |
| --- | --- | --- |
| `SessionServer`, `RolloutTraceStore`, `mini_agent` bridge/protocol, `TrialAgentLoop` state machine, sandbox cleanup | **Tier 1** (in-repo CPU contract tests) | 0 GPU, ~1–2 min |
| Weight sync, sleep/wakeup, rollout serving, TITO/prefix cache, partial-turn coexistence, loss/mask/advantage wiring | **Tier 1 + Tier 2** (live seam & 2-step update check) | 1–8 GPU, minutes |
| Major architecture refactor, precision/backend switch, schedule/algorithm change, release sign-off | **Tier 1 + Tier 2 + Tier 3** (external 8-GPU 5-step E2E + `step-5` offline eval) | 8 GPU, ~8–9.5 h |

## 0. Prerequisites

1. **Record exact code state**: run `git rev-parse HEAD` and `git status --short` (not only `git diff --stat`, which omits untracked files) in XTuner, the rollout backend, and—for Tier 3—`${AGENT_RL_SUITE_DIR}`. Also record actual imported module paths (`python3 -c "import xtuner, mini_agent; ..."`).
2. **Tier 1 & Tier 2 require no private suite**: all Tier 1 tests live inside XTuner `main`.
3. **Tier 3 external suite inputs** (fail fast if any required variable is unset):

| Variable | Purpose |
| --- | --- |
| `CI_SHARE_MODEL` | Model share root containing `Qwen3.5-9B` |
| `AGENT_RL_SUITE_DIR` | Versioned external SWE-rebench + Claude Code suite root (owns config, task data wiring, custom algorithms, runtime package, and eval scorer) |
| `AGENT_RL_DATA_DIR` | SWE-rebench training set and SWE-bench Verified (490 runnable tasks, denominator 500) dataset directory |
| `AGENT_RL_RUNTIME` | Self-contained runtime archive (or shared-FS read-only mount target) with Python 3.12, `mini_agent`, guest tools, and pinned `claude` binary |
| `SANDBOX_ENDPOINT` / `SANDBOX_PROJECT` / `SANDBOX_CREDENTIAL_FILE` | Sandbox platform endpoint, quota-checked project, and credential file |
| `ROUTED_PROXY_URL` / `ROUTED_PROXY_ADMIN_URL` | Session-sticky model proxy URL and admin URL |
| `AGENT_RL_BASELINE_DIR` | Same-recipe calibrated baseline directory (`tracker.jsonl` + per-checkpoint eval `summary.json`) |

## 1. Tier 1: In-Repo Agent RL Contract Suite (0 GPU)

Run directly from the XTuner repository root before allocating any GPU (set `CUDA_VISIBLE_DEVICES=""` to avoid GPU contention during local Ray startup, ensure `lmdeploy` is importable for Anthropic trace tests, and unset loopback proxy vars if running behind a proxy):

```bash
# Fast core contracts (no Ray, ~15 s)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/plugins" pytest -q \
    tests/rl/test_session_server_endpoints.py \
    tests/rl/test_session_server_trace.py \
    tests/rl/test_session_server_cross_weight_update_rollout.py \
    tests/rl/test_sandbox_cleanup_protocol.py \
    tests/plugins/mini_agent/test_bridge.py \
    tests/plugins/mini_agent/test_protocol.py

# Ray-backed TraceStore & direct session contracts (~30–60 s)
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/plugins" pytest -q \
    tests/rl/test_trace_store.py \
    tests/rl/test_trace_store_turn_provenance.py \
    tests/rl/test_direct_session_contracts.py
```

Add domain-specific suites when touching their surfaces: `test_session_finish_integration.py` / `test_trace_sessions_v3.py` (session finish & v3 traces), `test_sandbox_agent_loop_v3.py` / `test_session_server_connector_errors.py` (require `pytest-asyncio`), `test_session_server_multimodal.py` (multimodal), `test_partial_turn_coexistence.py` (partial-turn), `test_agent_loop_timeout_training.py` / `test_agent_timeout_verify.py` (timeout handling), `test_assistant_trace_rollback.py` (rollback), `test_sandbox_install.py` (install/mount), and `tests/plugins/mini_agent/{test_worker.py,test_cli_harnesses.py}` (worker requires `minisweagent`).

## 2. Tier 2: Live Train-Rollout Seam Check (GPU, Minutes)

Before burning an 8-GPU multi-hour run, verify the real producer-consumer seams that unit tests alone cannot prove:

1. **Offline training numerics (optional replay)**: running native `DEBUG_TRAIN` on a compatible `debug_rollout_N.pt` verifies `mask -> logprob -> advantage -> loss -> grad_norm -> parameter diff` cheaply. **Do not certify IPC weight sync from `debug_train` alone**: native `debug_train` returns after actor training without executing online rollout weight sync, and ordinary `train_rollout_*.jsonl` logs are not `.pt` replay inputs.
2. **Live 2-step colocate / update seam** (e.g., `tests/rl/test_qwen35_vl_moe_async_train_2step.py` for async colocate wiring, or a 2-step smoke on the target model/topology):
   - **Real weight delivery**: confirm `update_weights` actually changes rollout behavior (same fixed probe prompt shows non-zero `Δlogprob` after update; do not rely on HTTP `200`, `model_step` increment, or `loss` change alone).
   - **Cross-update continuity**: at least one multi-turn session spans a weight update cleanly without `TRACE_INCOMPLETE`.
   - **TITO & prefix integrity**: multi-turn tool calls (including key-order variance) keep single-segment continuity (`unpromoted_ancestor_tokens == 0`, no prefix-cache collapse).
   - **Finite numerics**: `mismatch/mismatch_k3_kl` is finite and within precision budget (`<= 0.0015` BF16, `<= 0.005` FP8); `grad_norm` is finite and non-zero.

## 3. Tier 3: External Long-Horizon E2E (Qwen3.5-9B + Claude Code + SWE-rebench)

Use Tier 3 only after Tier 1–2 pass. The external suite at `${AGENT_RL_SUITE_DIR}` owns the SWE-rebench recipe, custom RL algorithms, runtime packaging, and SWE-bench Verified (490 runnable tasks, denominator 500) scorer.

### 3.1 Pre-launch gates (fail fast before occupying 8 GPUs)

1. **L1 (`effective_config.json` check)**: run the suite's `--check` mode using the **exact same entrypoint and environment variables** as the real launch, and assert the emitted `effective_config.json` matches the locked recipe (do not infer schedule or precision indirectly after 8 hours of training):
   - **Reference grouped schedule**: `batch_groups=64`, `group_size=8` (nominal 512 attempts/outer step), `optimizer_steps=4`, `sync_weights_interval=1`, `over_sample_threshold=1.0`, `max_staleness=6`. Note: grouped async rollover still spans recent weight versions; do not assume zero staleness.
   - **Precision & harness**: single 8-GPU colocated node, `Qwen3.5-9B`, pinned `claude_code` binary (`2.1.349`), `train_on_timeout=False`, `require_reward_variation=True`, `min_valid_attempts=2`, plus explicit `mask_truncated_turns` and train/rollout precision flags matching the baseline.
   - **Runtime delivery**: if using shared-FS read-only `MountInstall`, ensure the runtime was published through a durable channel (or keep `ArchiveInstall` as an explicit fallback).
2. **L2 (single-sandbox probe)**: launch 1 real sandbox in `${SANDBOX_PROJECT}` via the suite's probe command and verify:
   - pinned `claude --version` succeeds under the non-root tool user;
   - data-plane model request through `${ROUTED_PROXY_URL}` reaches the backend (not just `/metrics` or `/health`);
   - sandbox teardown succeeds (`DELETE` returns `2xx`, followed by `GET` returning `404`—do not require `DELETE` itself to return `404`).

### 3.2 Training and offline evaluation

Keep training and per-checkpoint evaluation in **separate work directories** and isolate `EVALUATION=1` in a subshell so env vars never clobber later steps:

```bash
export MODEL_PATH="${CI_SHARE_MODEL}/Qwen3.5-9B"
export DATA_DIR="${AGENT_RL_DATA_DIR}"
export RUNTIME="${AGENT_RL_RUNTIME}"
export DBOX_ENDPOINT="${SANDBOX_ENDPOINT}"
export DBOX_PROJECT="${SANDBOX_PROJECT}"
export DBOX_CREDENTIAL_FILE="${SANDBOX_CREDENTIAL_FILE}"
export ROUTED_PROXY_URL="${ROUTED_PROXY_URL}"
export ROUTED_PROXY_ADMIN_URL="${ROUTED_PROXY_ADMIN_URL}"
export TRAIN_WORK_DIR="<unique train work dir>"

# Training (default TOTAL_TRAIN_STEPS=5, HF_INTERVAL=5)
(
  export WORK_DIR="${TRAIN_WORK_DIR}"
  export NODES=1 TOTAL_TRAIN_STEPS=5 HF_INTERVAL=5
  bash "${AGENT_RL_SUITE_DIR}/run.sh"
)

# Offline evaluation for step-5 (re-evaluate base whenever model, template, parser,
# backend, or harness binary changed)
(
  export EVALUATION=1
  export MODEL_PATH="${TRAIN_WORK_DIR}/<timestamp>/hf/hf-step-5/actor"
  export WORK_DIR="${TRAIN_WORK_DIR}/eval/step-5"
  export NODES=1 CONCURRENCY=64
  bash "${AGENT_RL_SUITE_DIR}/run.sh"
)
```

*(Adapt launch flags if your suite uses an explicit evaluation flag such as `--evaluation` or a cluster wrapper, while preserving separate `WORK_DIR`s and identical runtime/template.)*

### 3.3 Reference curve (Qwen3.5-9B + Claude Code `2.1.349` + SWE-rebench / Verified 490)

Reference measurement on a single 8xH200 node with **BF16 train + FP8 TP1 rollout** and grouped schedule (`64x8`, `optimizer_steps=4`, `sync_weights_interval=1`, `over_sample_threshold=1.0`, `max_staleness=6`, `TOTAL_TRAIN_STEPS=5`):

| Outer step (`opt`) | `eval accuracy_full` (`/500`) | `eval accuracy_valid` | `raw_rewards/mean` | `mismatch_k3_kl` | `response_len/mean` | Cum. train wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` (`base`) | `0.494` (`247`) | `0.504` (`247/490`) | — | — | — | `0 h` |
| `5` (`20 opt`) | `0.576` (`288`, `+8.2 pt`) | `0.589` (`288/489`) | `0.524` | `0.0034` | `13.2k` | `~8.1 h` |

**Thresholds against this BF16-train + FP8-rollout 5-step reference**:

| Metric | Method | Threshold | Notes |
| --- | --- | --- | --- |
| `eval accuracy_full` (`step-5`) | absolute | `>= 0.551` (`ref - 0.025`) and `>= base + 0.050` | Reference jumps `+8.2 pt` by step 5 |
| `mismatch/mismatch_k3_kl` | value, stepwise | `<= 0.005` (FP8 rollout) / `<= 0.0015` (BF16 rollout) | Compare absolutely, never relatively; inspect step 1 (`lag=0`) separately |
| `response/raw_rewards/mean` | absolute | `< 0.08` vs same-recipe tracker | Always inspect alongside pre-filter natural pass rate |
| `response/response_len/mean` | relative | `< 25%` (triage reference) | Watch for repetition blow-up |
| `time/step` | — | reference only | Sensitive to sandbox cluster load |

## 4. Verification Rules & Verdict Classification

Never eyeball logs and never allow missing/NaN inputs to pass silently. Classify every Tier 3 run with **fail-closed** checks across three independent dimensions (do not let an infrastructure warning erase a concurrent product failure—report both):

### 4.1 Infrastructure validity (`INFRA_INVALID`)

Check observability events (`events.*.jsonl`), runtime logs, and eval `summary.json`:

- **Mount / install**: `HARNESS_MOUNT_MISSING == 0` and `HARNESS_INSTALL_FAILED == 0`.
- **Full-scope attempt non-completion rate**: compute `(failed + timeout) / (completed + failed + timeout)` across deduplicated attempts (never put `timeout` only in the denominator). Flag `INFRA_INVALID` above `15%` (warn above `10%`), and surface single-step stall spikes caused by proxy idle TCP drops or sandbox admission throttling.
- **Offline eval conservation**: for SWE-bench Verified 490, require `completed + remaining_failures == 490`, `reward1 <= completed`, `completed >= 485`, and `remaining_failures <= 5`.
- **Step completeness**: tracker must reach the full requested outer step count (`5` by default); do not silently truncate or compare mismatched step IDs.

### 4.2 Product / verification contract integrity (`CONTRACT_FAIL` — never classify as infra)

- **`TRACE_INCOMPLETE == 0`**: check post-execution trace export/settlement records (`stage="trace"` / `attempt_finished`), not only `phase == "trial/run"`, because export failures occur after sandbox execution finishes.
- **TITO & prefix health**: `unpromoted_ancestor_tokens == 0`; watch LMDeploy prefix cache hit rate and `truncated_masked_tokens` share.
- **Eval provenance & completeness**: every requested checkpoint (`{base, 5}`) must be present, non-duplicate, and bound to the actual `MODEL_PATH` / checkpoint path recorded by the eval producer (prevent accidentally submitting duplicate summaries or omitting required eval points).
- **Finite metrics**: any `NaN`/`Inf` or missing required column in `tracker.jsonl` is an immediate failure.

### 4.3 Accuracy comparison (`ACCURACY_FAIL`)

**Strict same-recipe baseline rule**: only assert hard pass/fail thresholds against a baseline recorded with the **exact same recipe** (same train/rollout precision, schedule, optimizer, advantage/IS config, harness binary, and dataset). Do **not** merge metrics from different recipes (for example, FP8-train vs BF16-train runs) into one hardcoded baseline. If no same-recipe calibrated baseline exists yet in `${AGENT_RL_BASELINE_DIR}`, report observed numbers and coverage gaps without issuing a merge-ready `PASS`.

1. **Training tracker comparison**: reuse XTuner's existing `autotest/utils/check_metric.py::check_rl_result` (which filters outer RL step summaries via `RL_STEP_SUMMARY_MARKER = "response/rewards/mean"` and rejects non-finite values):

   ```python
   import json, math, sys
   sys.path.insert(0, "autotest")
   from utils.check_metric import check_rl_result

   # Fail-closed pre-check: require exact step coverage and finite values before comparing.
   def load_outer_steps(path):
       rows = [json.loads(line) for line in open(path) if line.strip()]
       return [r for r in rows if "response/rewards/mean" in r]

   cur_rows = load_outer_steps(CUR_TRACKER)
   assert len(cur_rows) == EXPECTED_STEPS, f"got {len(cur_rows)} outer steps, expected {EXPECTED_STEPS}"
   for r in cur_rows:
       for k in ("response/raw_rewards/mean", "mismatch/mismatch_k3_kl"):
           assert k in r and math.isfinite(r[k]), f"missing/non-finite {k} at step {r.get('step')}"

   k3_limit = 0.005 if ROLLOUT_PRECISION == "fp8" else 0.0015
   assert_info = {"check_metrics": [
       {"metric": "response/raw_rewards/mean", "threshold": 0.08, "method": "absolute", "operator": "<"},
       {"metric": "mismatch/mismatch_k3_kl", "threshold": k3_limit, "method": "value", "operator": "<="},
       {"metric": "response/response_len/mean", "threshold": 0.25, "method": "relative", "operator": "<"},
   ]}
   ok, msg = check_rl_result("agent-rl-swe-rebench", BASE_TRACKER, CUR_TRACKER, assert_info)
   assert ok, msg
   ```

2. **Mirror metrics (mandatory whenever `require_reward_variation=True`)**: report pre-filter natural pass rate, filtered/expired sample counts, and post-filter `response/raw_rewards/mean` side by side so survivor bias cannot hide a collapse.
3. **Offline evaluation**: report both `accuracy_full` (`/500`) and `accuracy_valid` (`/completed`) per checkpoint (`base`, `step-5`), plus per-task paired diff against the same-recipe baseline when available. Compare `mismatch/mismatch_k3_kl` **absolutely**, never relatively, and inspect step-1 (`lag=0`) separately from later async steps.

## 5. Interpreting Results

- **`base` (`step-0`) drops**: check pinned `claude` binary version, chat template, tool/reasoning parser, `max_turns`/`max_output`, and sandbox image before blaming RL training.
- **`mismatch_k3_kl` spikes or prefix cache collapses**: check TITO token alignment, key-order recovery, IPC weight sync (`Δlogprob` probe), and FP8/BF16 quantization settings.
- **Training `raw_rewards` looks flat while offline eval stalls**: check pre-filter natural pass rate and `effective_config.json` (`optimizer_steps`, `sync_weights_interval`, `over_sample_threshold`, `max_staleness`, `mask_truncated_turns`).
- **Mass fast failures or hours-long zero-request stall**: check `HARNESS_MOUNT_MISSING` (shared-FS runtime missing), sandbox admission/quota errors, or idle TCP drops across long `actor_fit` pauses (never confuse normal `actor_fit` with a stall).
- **Late-step eval collapse after healthy early steps**: inspect `response_len/mean`, tail truncation share (`truncated_masked_tokens`), and harness format/rollback rates for repetition or protocol drift.

## 6. Report

Report concisely in fixed order, explicitly distinguishing measured facts from inferences and noting unverified boundaries:

1. **Verdict**: `PASS` / `CONTRACT_FAIL` / `ACCURACY_FAIL` / `INFRA_INVALID` (or `OBSERVED_ONLY` when no same-recipe baseline exists).
2. **Tier coverage**: which of Tier 1 / Tier 2 / Tier 3 ran and what was skipped.
3. **Metric & mirror table**: same-recipe Baseline vs Current vs Diff for training tracker (including pre-/post-filter mirror stats) and offline eval (`accuracy_full`, `accuracy_valid`, `completed`, `remaining_failures`).
4. **Infra & contract counts**: `HARNESS_MOUNT_MISSING`, `HARNESS_INSTALL_FAILED`, `TRACE_INCOMPLETE`, `(failed + timeout) / non_cancelled`, `unpromoted_ancestor_tokens`.
5. **Provenance**: XTuner / backend / suite commits + `git status --short`, actual imported paths, `effective_config.json`, `tracker.jsonl`, and `summary.json` paths.
6. **Next step**: concrete triage target on failure, infra fix on `INFRA_INVALID`, or exact remaining gaps before merge.

## 7. Cleanup

1. Stop only Ray/worker processes and eval jobs belonging to **this run** (never run an unscoped `ray stop --force` on a shared multi-tenant node).
2. Verify all sandboxes created by this run in `${SANDBOX_PROJECT}` have drained to zero so orphaned containers do not lock project quota.
3. Keep `effective_config.json`, `tracker.jsonl`, eval `summary.json`, and verification output for the record; remove large unreferenced temporary HF checkpoints once closed.
