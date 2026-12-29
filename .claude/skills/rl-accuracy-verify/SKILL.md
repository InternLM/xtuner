---
name: rl-accuracy-verify
description: Verify that a new change to XTuner does not regress RL training accuracy, by running the GRPO (Qwen3-8B gsm8k), OPD (Qwen3-VL-2B multi-teacher rollout MOPD), disaggregated PPO (Qwen3.5-35B-A3B), colocated PPO (Qwen3-30B-A3B gsm8k), disk-resident Train-Teacher MOPD (Qwen3.5-9B + 27B/35B-A3B, SP=4), and colocated pure-multimodal reasoning PPO (Qwen3.5-35B-A3B Science-VL + ZeroBench-Gold) end-to-end trainings and comparing their tracker metrics against fixed baselines. Use when the user asks to validate RL precision/accuracy of a modification, run GRPO/OPD/MOPD/PPO accuracy checks, or do an RL e2e regression before merging.
---

# RL Accuracy Verification (GRPO + OPD + PPO + Train-Teacher MOPD)

Verify a code change keeps GRPO, OPD (rollout-teacher & disk-resident train-teacher MOPD), and PPO
(disaggregated / colocated) training accuracy aligned with baselines.
All runs need a single 8-GPU node: GRPO takes ~40 min (45 steps), rollout-teacher OPD takes ~15 min
(25 steps) up to a few hours (50 steps), disaggregated PPO (4 train + 4 rollout) takes ~2 h (32 steps),
colocated PPO takes ~35 min (16 steps), disk-resident Train-Teacher MOPD (SP=4) takes ~55 min (32 steps),
and colocated pure-multimodal reasoning PPO takes ~62 min (16 steps + 2 evals).

Before launching anything, present an experiment card (目标 / 判读标准 / 最小规模 / 前置条件)
per the collaboration workflow and wait for confirmation.

## 0. Prerequisites

1. **Record the code version under test**: `git rev-parse HEAD` (+ `git diff` stat if the tree is dirty).
   The report must name the exact commit the numbers came from.
2. **Check inputs exist** (fail fast if any is missing). Paths below use the share roots
   `CI_SHARE_MODEL` / `CI_SHARE_DATA` — export them first, pointing at your cluster's
   model and data share directories:
   - GRPO: `${CI_SHARE_MODEL}/Qwen3-8B`,
     `${CI_SHARE_DATA}/gsm8k/train-mini.jsonl`,
     `${CI_SHARE_DATA}/gsm8k/test.jsonl`
   - OPD: MODEL_PATH `${CI_SHARE_MODEL}/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203`,
     teachers `${CI_SHARE_MODEL}/Qwen3-4B-Instruct-2507` and
     `${CI_SHARE_MODEL}/Qwen3-VL-4B-Instruct`,
     data `${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_{train,eval}.json`
   - Train-Teacher disk MOPD (SP=4): Student `${CI_SHARE_MODEL}/Qwen3.5-9B`,
     teachers `${CI_SHARE_MODEL}/Qwen3.5-27B` and `${CI_SHARE_MODEL}/Qwen3.5-35B-A3B`,
     data `${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_train.json`
   - Colocated pure-multimodal reasoning PPO: `${CI_SHARE_MODEL}/Qwen3.5-35B-A3B`,
     data `${CI_SHARE_DATA}/rl_vl_science_zerobench/{train_meta,eval_meta}.json`,
     judgers `${CI_SHARE_DATA}/rl_vl_science_zerobench/code-snapshot-v7/trainkit/src`

## 1. GRPO accuracy run

Launch (from the repo root):

```bash
bash -x examples/v1/scripts/run_rl.sh autotest/config/rl_qwen3_gsm8k_grpo.py "lmdeploy" \
    ${CI_SHARE_MODEL}/Qwen3-8B \
    ${CI_SHARE_DATA}/gsm8k/train-mini.jsonl \
    ${CI_SHARE_DATA}/gsm8k/test.jsonl
```

Shape: 3 epochs over 1000 gsm8k prompts, global_batch_size 64 → exactly 45 RL steps (the baseline
has 45 step-summary lines; `check_rl_result` asserts equal step counts, so do not change
`total_epochs`/`global_batch_size`/dataset size). Expected wall time: under 40 min.

**Baseline**: `${CI_SHARE_BASELINE}/qwen3-rl-lmdeploy/tracker.jsonl`
(`CI_SHARE_BASELINE` = the e2e baseline store root, i.e. the directory configured as
`base_path.base_baseline_path` in `autotest/config.yaml`).
Average of 5 historical runs.

**Thresholds** (from the GRPO e2e spec):

| metric | method | threshold |
|---|---|---|
| `eval/accuracy` | absolute | < 0.05 (final step only — see below) |
| `response/rewards/mean` | absolute | < 0.1 |
| `mismatch/mismatch_k3_kl` | absolute | <= 0.0001 |
| `response/response_len/mean` | relative | < 12% |
| `time/step` | absolute | < 10 s |
| e2e wall time | — | < 40 min |

**Compare** by calling the existing checker — do not reimplement comparison logic. Run it from the
results directory (it imports matplotlib and `publish_comparison_report` writes plots into
`$CWD/$GITHUB_RUN_ID`, default `./0/`):

```python
import sys
sys.path.insert(0, "autotest")  # path to the repo's autotest dir
from utils.check_metric import check_rl_result

assert_info = {"check_metrics": [
    {"metric": "response/rewards/mean", "threshold": 0.1, "method": "absolute", "operator": "<"},
    {"metric": "mismatch/mismatch_k3_kl", "threshold": 0.0001, "method": "absolute", "operator": "<="},
    {"metric": "response/response_len/mean", "threshold": 0.12, "method": "relative", "operator": "<"},
    {"metric": "time/step", "threshold": 10, "method": "absolute", "operator": "<"},
]}
ok, msg = check_rl_result("grpo-gsm8k", BASE_TRACKER, CUR_TRACKER, assert_info)
```

Note: `check_rl_result` aggregates `response/rewards/mean` and `response/response_len/mean` with p80
across steps by default (`RL_PERCENTILE_METRICS`); other metrics are compared stepwise.

**`eval/accuracy` must be compared separately**: the baseline tracker records it only once, at the
final step (step 45, value 0.9007), while the config evaluates at steps 0/15/30/45. Putting it in
`check_metrics` fails with a series-length mismatch. Instead compare the final-step value directly
(final-point-only check is deliberate — the stored baseline has no earlier eval points; OPD below
checks every eval point because its golden values were recorded per point):

```python
import json

def final_eval_acc(path):
    vals = [r["eval/accuracy"] for line in open(path)
            if "eval/accuracy" in (r := json.loads(line))]
    return vals[-1]

assert abs(final_eval_acc(CUR_TRACKER) - final_eval_acc(BASE_TRACKER)) < 0.05
```

## 2. OPD accuracy run (multi-teacher MOPD, rollout teachers)

Single 8-GPU node: 6 student workers + 2 teachers (1 replica x 1 worker each).
The launch script starts the two teacher HTTP servers, injects `XTUNER_OPD_TEACHER_ENDPOINTS_JSON`,
then runs the RL training. Verified scale for accuracy checks: `TOTAL_TRAIN_STEPS=25` (constant LR,
no warmup, so steps 0-25 are identical to the 50-step variant; the gsm8k gain shows by step 10).
One 25-step run takes ~15 min on 8xH200.

```bash
export MODEL_PATH=${CI_SHARE_MODEL}/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203
export DATA_PATH=${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_train.json
export EVAL_DATA_PATH=${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_eval.json
export GSM8K_TEACHER_MODEL_PATH=${CI_SHARE_MODEL}/Qwen3-4B-Instruct-2507
export GEO3K_TEACHER_MODEL_PATH=${CI_SHARE_MODEL}/Qwen3-VL-4B-Instruct
export OPD_CONFIG_PATH=recipe/on_policy_distillation/config/rl_qwen3_vl_2b_sampled_token_mopd_rollout_teacher.py
export XTUNER_USE_LMDEPLOY=1 XTUNER_USE_FA3=1
export TOTAL_TRAIN_STEPS=25 TRAIN_BATCH_SIZE=128 EVALUATE_STEP=5
export XTUNER_RL_NUM_WORKERS=6 MOPD_TEACHER_NUM_REPLICAS=1 MOPD_TEACHER_REPLICA_NUM_WORKERS=1
export WORK_DIR=<work dir for this run>

# Positional args are required: STUDENT_MODEL_PATH DATA_PATH
bash recipe/on_policy_distillation/scripts/run_sampled_token_mopd.sh "$MODEL_PATH" "$DATA_PATH"
```

The script partitions the node's GPUs itself (teachers first, students get the rest via
`STUDENT_CUDA_VISIBLE_DEVICES`) and starts/stops the teacher servers and Ray via an EXIT trap — do
not set `CUDA_VISIBLE_DEVICES` yourself.

**Baseline** (golden values): 3-run mean measured 2026-10-26 on the config above at
`TOTAL_TRAIN_STEPS=25` (commit `4e7db028`, lmdeploy main, ray 2.56, transformers 5.20.1).
Metric mapping: `distill_kl` = `distillation/reduced_distillation_kl`,
`abs_loss` = `distillation/reduced_distillation_abs_loss`, `rewards` = `response/rewards/mean`,
`gsm8k_acc` = `eval/gsm8k/acc`, `geo3k_acc` = `eval/geo3k/acc`.

| step | distill_kl | abs_loss | rewards | gsm8k_acc | geo3k_acc |
|------|------------|----------|---------|-----------|-----------|
|    0 |          - |        - |       - |    0.4339 |    0.2601 |
|    5 |     0.3260 |   0.4640 |  0.5286 |    0.5972 |    0.2686 |
|   10 |     0.3305 |   0.4617 |  0.6156 |    0.6871 |    0.2830 |
|   15 |     0.3162 |   0.4576 |  0.5914 |    0.6990 |    0.2745 |
|   20 |     0.3129 |   0.4422 |  0.6794 |    0.6904 |    0.3040 |
|   25 |     0.3118 |   0.4438 |  0.5771 |    0.6811 |    0.2945 |

**Compare at every eval point (steps 0/5/10/15/20/25), not just the final step.** The current run's
tracker is at `$WORK_DIR/<exp>/logs/exp_tracking/tracker.jsonl`; eval metrics are on the eval rows
(step 0 is the eval-only row before training), training metrics on the RL step-summary rows
(`response/rewards/mean` present; step N = row N).

**Thresholds** (measured max run-to-run deviation x 1.5 margin, N=3, 25 steps), applied per eval
point against the golden table:

| metric | threshold | measured max dev |
|---|---|---|
| `distillation/reduced_distillation_kl` | absolute < 0.03 | 0.0174 |
| `distillation/reduced_distillation_abs_loss` | absolute < 0.03 | 0.0179 |
| `response/rewards/mean` | absolute < 0.08 | 0.0523 |
| `eval/gsm8k/acc` | absolute < 0.03 | 0.0169 |
| `eval/geo3k/acc` | absolute < 0.04 | 0.0225 |
| `response/response_len/mean` | relative < 18% | 12.1% |
| `time/step` | relative < 10% (reference only; machine-dependent) | 4.3% |

In k1 loss mode `opd_reverse_kl` == `reduced_distillation_kl` and `opd_abs_logprob_loss` ==
`reduced_distillation_abs_loss` (verified numerically identical) — do not check both.

The config's docstring holds a 50-step reference table (recorded 2026-07-31); steps 0-25 of a
25-step run match it (e.g. step-25 distill_kl 0.3165 vs 0.3167). Steps 30-50 have no calibrated
thresholds yet — record a 50-step CI baseline before tightening that range.

Reference comparison snippet:

```python
import json

def series(path, metric, marker="response/rewards/mean"):
    vals = []
    for line in open(path):
        r = json.loads(line)
        if isinstance(r, dict) and marker in r and metric in r:
            vals.append(r[metric])
    return vals

# eval metrics live on eval-point rows (steps 0/5/.../25), keyed separately:
# series(path, "eval/gsm8k/acc", marker="eval/gsm8k/acc")
```

## 3. Disaggregated PPO accuracy run (Qwen3.5-35B-A3B, 4 train + 4 rollout)

Config: `autotest/config/rl_ppo_qwen35_35b_a3b.py` (CI job `qwen3-5-rl-lmdeploy-ppo-separated` in
`autotest/config.yaml`). Train and rollout run on separate GPUs of the same node: 4 FSDP-EP4 train
workers (actor + in-process critic) + 4 LMDeploy rollout workers (EP4, TP1). Data is gsm8k,
`total_train_steps = 32`, eval at steps 0 and 32 (1320 prompts). One run takes ~2 h on 8xH200;
run-to-run `time/step` noise is large (~30%, see the calibration note below) — judge speed only on
step-level distributions, never on a single run.

```bash
export WORK_DIR=<work dir for this run>
export MODEL_PATH=${CI_SHARE_MODEL}/Qwen3.5-35B-A3B
export DATA_PATH=${CI_SHARE_DATA}/gsm8k/train-mini.jsonl
export EVAL_DATA_PATH=${CI_SHARE_DATA}/gsm8k/test.jsonl
export XTUNER_USE_LMDEPLOY=1 XTUNER_USE_FA3=1
bash autotest/utils/ci_run_rl.sh GPU lmdeploy autotest/config/rl_ppo_qwen35_35b_a3b.py \
    "$MODEL_PATH" "$DATA_PATH" "$EVAL_DATA_PATH"
```

Tracker: `$WORK_DIR/<timestamp>/logs/exp_tracking/tracker.jsonl`.

**Baseline** (32-step run 2026-11-30, work_dirs/qwen3-5-rl-lmdeploy-ppo-separated_new2; copy its
tracker.jsonl into the e2e baseline store as `qwen3-5-rl-lmdeploy-ppo-separated/tracker.jsonl`
before comparing). Key golden values:

| metric | value |
|---|---|
| `eval/accuracy` step 0 / step 32 | 0.6702 / 0.9659 |
| `response/rewards/mean` step 1 / last | 0.4141 / 1.0 (saturates ~step 24) |
| `response/response_len/mean` (mean over steps) | 1203 |
| `mismatch/mismatch_k3_kl` (mean over steps) | 0.00072 |
| `response/critic/value_loss` (mean over steps) | 0.0304 |
| `mismatch/mismatch_rollout_ppl` (mean over steps) | 1.233 |
| `time/step` (median) | ~165 s |

**Thresholds** (run-to-run deviation across same-config runs x safety margin):

| metric | method | threshold |
|---|---|---|
| `eval/accuracy` | absolute | < 0.05 (2 eval points, both checked) |
| `response/rewards/mean` | absolute | < 0.1 |
| `response/response_len/mean` | relative | < 25% (length drifts as the policy saturates) |
| `mismatch/mismatch_k3_kl` | absolute, stepwise | < 0.001 (baseline ~7e-4, measured max run-to-run dev 5e-4) |
| `response/critic/value_loss` | absolute, aggregate p80 | < 0.03 (baseline ~0.03, measured p80 dev <= 0.014, single-step spikes up to 0.08) |
| `time/step` | relative, aggregate p80 | < 30% (machine-dependent, reference only) |

Notes:
- `response/rewards/mean` and `response/response_len/mean` are aggregated at p80 by default
  (`RL_PERCENTILE_METRICS` in `autotest/utils/check_metric.py`); everything else is stepwise.
- `mismatch/mismatch_k3_kl` here averages ~7e-4 (the rollout-IS path computes it even with
  `use_kl_loss=False`); compare it **absolutely**, never relatively — its run-to-run relative
  deviation reaches 77% while absolute stays under 5e-4. `mismatch/mismatch_rollout_ppl` (~1.23)
  is also logged if needed for triage.
- Critic metrics come from `response/critic/*` on the step-summary rows: `value_loss` is asserted
  (p80, absolute); `grad_norm` is logged but **not asserted** — its run-to-run noise (max dev 7.3
  vs mean 4.75) exceeds the signal, so treat it as triage data only.
- The tracker has exactly 2 `eval/accuracy` rows (steps 0/32); `check_rl_result` compares them
  stepwise, and the baseline must come from the same 32-step config or series lengths mismatch.
- Trainer-visible memory rows now carry `torch_max_allocated`/`cuda_used` etc. via
  `get_device_memory_stats` — useful for OOM triage but not asserted.
- Reward saturates at 1.0 late in training, so `response/rewards/mean` late-step drift is a weak
  signal; weight step-1/early-step deviations more when diagnosing.

## 4. Colocated PPO accuracy run (Qwen3-30B-A3B, 8 GPUs)

Config: `autotest/config/rl_ppo_qwen3_30b_a3b_colocate.py` (CI job `qwen3-rl-lmdeploy-ppo-colocate` in
`autotest/config.yaml`). Train (FSDP-EP8, actor + critic) and LMDeploy rollout (EP8, TP1) colocate on
the same 8 GPUs with IPC weight sync. Data is gsm8k (`train.jsonl` / `test.jsonl`), `total_train_steps = 16`,
`train_batch_size = 128`, `prompt_repeat_k = 1`, eval at step 0 (~35 min on 8xH200).

```bash
export WORK_DIR=<work dir for this run>
export MODEL_PATH=${CI_SHARE_MODEL}/Qwen3-30B-A3B
export DATA_PATH=${CI_SHARE_DATA}/gsm8k/train.jsonl
export EVAL_DATA_PATH=${CI_SHARE_DATA}/gsm8k/test.jsonl
export XTUNER_USE_LMDEPLOY=1
export XTUNER_DETERMINISTIC=true

bash examples/v1/scripts/run_rl.sh \
    autotest/config/rl_ppo_qwen3_30b_a3b_colocate.py \
    lmdeploy \
    "${MODEL_PATH}" \
    "${DATA_PATH}" \
    "${EVAL_DATA_PATH}"
```

Tracker: `$WORK_DIR/<timestamp>/logs/exp_tracking/tracker.jsonl`.

**Baseline** (16-step run 2026-12-02, `work_dirs/qwen3-rl-lmdeploy-ppo-colocated-gsm8k-ipc`; copy its
`tracker.jsonl` into the e2e baseline store as `qwen3-rl-lmdeploy-ppo-colocate/tracker.jsonl`
before comparing). Key golden values:

| metric | value |
|---|---|
| `response/rewards/mean` step 1 / last | 0.8047 / 0.9766 |
| `response/raw_rewards/mean` step 1 / last | 0.8047 / 0.9766 |
| `response/response_len/mean` (mean over steps) | 723.0 |
| `mismatch/mismatch_k3_kl` (mean over steps) | 0.00072 |
| `response/critic/value_loss` (mean over steps) | 0.0586 |
| `time/step` (median) | ~133 s |

**Thresholds**:

| metric | method | threshold |
|---|---|---|
| `response/rewards/mean` | absolute | < 0.1 |
| `response/raw_rewards/mean` | absolute | < 0.1 |
| `response/response_len/mean` | relative | < 25% |
| `mismatch/mismatch_k3_kl` | absolute, stepwise | < 0.001 |
| `response/critic/value_loss` | absolute, aggregate p80 | < 0.03 |
| `time/step` | relative, aggregate p80 | < 30% (machine-dependent, reference only) |

## 5. Train-Teacher disk-resident MOPD accuracy run (Qwen3.5-9B + 27B/35B-A3B, SP=4, 8 GPUs)

Config: `autotest/config/rl_qwen35_9b_mopd_disk_sp4.py` (CI job `qwen3-5-rl-lmdeploy-mopd-disk-sp4` in
`autotest/config.yaml`). Single 8-GPU node with colocated Student training (`Qwen3.5-9B` Dense BF16,
`sp_size = 4`, `ep_size = 1`, `swap_optimizer = True`), LMDeploy rollout (`tp = 2`), and two
heterogeneous `residency="disk"` training-engine Teachers (`Qwen3.5-27B` Dense `ep_size = 1` for
`openai/gsm8k` + `Qwen3.5-35B-A3B` MoE `ep_size = 8` for `hiyouga/geometry3k`) with single-flight
`train_teacher_prefetch = True`. Data is GSM8K + Geometry3K (`gsm8k_geo3k_train.json`),
`total_train_steps = 32`, `train_batch_size = 16`, `prompt_repeat_k = 2`, `top_k = 8`,
`pack_max_length = 4096` (~55 min on 8xH200). Exercises disk-teacher rebuild across steps (`DeviceMesh`
caching / PG reuse), SP=4 across dense + MoE hybrid linear-attention models, multimodal `mm_info`
ref sharing (`prompt_repeat_k = 2`), and Top-K reverse-KL distillation.

```bash
export WORK_DIR=<work dir for this run>
export MODEL_PATH=${CI_SHARE_MODEL}/Qwen3.5-9B
export TEACHER_27B_MODEL_PATH=${CI_SHARE_MODEL}/Qwen3.5-27B
export TEACHER_35B_MODEL_PATH=${CI_SHARE_MODEL}/Qwen3.5-35B-A3B
export DATA_PATH=${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_train.json
export EVAL_DATA_PATH=""
export XTUNER_USE_LMDEPLOY=1 XTUNER_USE_FA3=1
export LMDEPLOY_FP32_MAMBA_SSM_DTYPE=1
export NCCL_CUMEM_ENABLE=0 GRPC_ENABLE_HTTP_PROXY=0 NVSHMEM_INFO=0
export TRAIN_SP_SIZE=4 TOTAL_TRAIN_STEPS=32 TEACHER_PREFETCH=1 SWAP_OPTIMIZER=1

# Do not enable set -o pipefail around run_rl.sh (Ray readiness retry loop handles non-zero exits)
bash examples/v1/scripts/run_rl.sh \
    autotest/config/rl_qwen35_9b_mopd_disk_sp4.py \
    lmdeploy \
    "${MODEL_PATH}" \
    "${DATA_PATH}" \
    "${EVAL_DATA_PATH}"
```

Tracker: `$WORK_DIR/<timestamp>/logs/exp_tracking/tracker.jsonl` (`exp_tracker="jsonl"`).

**Baseline**: `${CI_SHARE_BASELINE}/qwen3-5-rl-lmdeploy-mopd-disk-sp4/tracker.jsonl`
(32-step run 2026-12-25 on `upstream/main` commit `17fcdf7e`, 8xH200, LMDeploy `main` / 0.18.0+,
with official `${CI_SHARE_DATA}/on_policy_distillation/gsm8k_geo3k_train.json`). Key golden values:

| metric | value |
|---|---|
| `distillation/reduced_topk_opd_kl` step 1 / mean / step 32 | 0.0648 / 0.0596 / 0.0582 |
| `distillation/reduced_topk_opd_overlap_fraction` step 1 / mean / step 32 | 0.7587 / 0.7594 / 0.7572 |
| `distillation/reduced_topk_opd_student_selected_mass` (mean / min) | 0.9943 / 0.9915 |
| `distillation/reduced_topk_opd_teacher_selected_mass` (mean / min) | 0.9963 / 0.9943 |
| `mismatch/mismatch_k3_kl` (mean / max) | 0.00028 / 0.00036 |
| `response/rewards/mean` (mean over steps) | 0.4667 |
| `response/response_len/mean` (mean over steps) | 1549.9 |
| `train_metrics/worker_0/step_avg_max_memory` (steps 2–32) | 19.12 GB (drift < 0.02 GB) |
| `time/step` (median, steps 2–32) | ~90.1 s |

**Thresholds** (calibrated from 2 same-config `main` runs on the same 8xH200 node x safety margin):

| metric | method | threshold | measured run-to-run dev |
|---|---|---|---|
| `distillation/reduced_topk_opd_kl` | absolute, aggregate p80 | < 0.01 | 0.0026 (max 0.0047) |
| `distillation/reduced_topk_opd_overlap_fraction` | absolute, aggregate p80 | < 0.02 | 0.0035 (max 0.0069) |
| `distillation/reduced_topk_opd_student_selected_mass` | absolute, stepwise | < 0.01 | 0.0017 |
| `distillation/reduced_topk_opd_teacher_selected_mass` | absolute, stepwise | < 0.01 | 0.0015 |
| `mismatch/mismatch_k3_kl` | absolute, stepwise | < 0.001 | 0.00003 |
| `response/rewards/mean` | absolute (default p80) | < 0.15 | 0.0869 (BS=16 variance) |
| `response/response_len/mean` | relative (default p80) | < 15% | 4.2% |
| `time/step` | relative, aggregate p80 | < 30% (reference only) | 5.9% |

**Compare** using the standard `check_rl_result` checker with the `assert_info` from
`autotest/config.yaml` (`qwen3-5-rl-lmdeploy-mopd-disk-sp4`):

```python
import sys, yaml
sys.path.insert(0, "autotest")
from utils.check_metric import check_rl_result

cfg = yaml.safe_load(open("autotest/config.yaml"))
assert_info = cfg["case"]["qwen3-5-rl-lmdeploy-mopd-disk-sp4"][0]["assert_info"]
ok, msg = check_rl_result("qwen3-5-rl-lmdeploy-mopd-disk-sp4", BASE_TRACKER, CUR_TRACKER, assert_info)
```

Notes:
- Keep `LMDEPLOY_FP32_MAMBA_SSM_DTYPE=1` set for Qwen3.5 GatedDeltaNet / SSM parity; omitting it
  inflates `mismatch/mismatch_k3_kl`.
- In `loss_mode="reverse"`, `distillation/reduced_topk_opd_loss` == `distillation/reduced_topk_opd_kl`
  (numerically identical) — check `reduced_topk_opd_kl` only.
- Also inspect `logs/rank_0.log` after the run for hard residency invariants: zero `Could not resolve
  the process group` errors on Step 2+ disk Teacher rebuilds, zero `invalid_train_groups/samples`,
  residual GPU `allocated < 0.2 GB` after each disk Teacher release, and flat Student GPU peak
  (`step_avg_max_memory` Step 2→32 drift `< 0.5 GB`) and Driver RSS (`~1.45–1.50 GiB`).
- Optional feature toggles on the same config (for targeted PR verification beyond the default
  baseline): `SKIP_UNUSED_OLD_LOGPROBS=1` (pure Top-K zero-forward Stage 1 fast path, when supported
  by the branch) and `ENABLE_MOE_FP8=1` (MoE-only tilewise FP8 on the 35B-A3B Teacher).

## 6. Colocated Pure-Multimodal Reasoning PPO accuracy run (Qwen3.5-35B-A3B VL, 8 GPUs)

Config: `autotest/config/rl_ppo_qwen35_35b_a3b_vl_colocate.py` (CI job `qwen3-5-rl-vl-lmdeploy-ppo-colocate` in
`autotest/config.yaml`). Train (`FSDP4 x EP2`, actor + critic, unfrozen vision tower and projector,
`swap_optimizer=True`) and LMDeploy rollout (`EP2, TP1`, R3 routed-experts replay) colocate on the same 8 GPUs
with IPC weight sync and `DecoupledGAEAdvantageConfig` (`actor_length_adaptive_alpha = 2.0`). Data is 100% pure
multimodal (`${CI_SHARE_DATA}/rl_vl_science_zerobench`: `560` train / `100` eval samples across single- and
multi-image `science_vl` [MicroVQA, SFE Astro/Earth, SciDoc-rule] + `zerobench` [numeric & counting], scored on
signed `[-1, +1]` rewards by the delivery v7 deterministic `VLRuleJudgerConfig` and `GoldRuleJudgerConfig`),
`total_train_steps = 16`, `train_batch_size = 32`, `prompt_repeat_k = 4`, eval at steps 0 and 16 (~62 min on 8xH200).
Set `XTUNER_USE_FA3=0` for `Qwen3.5-35B-A3B` `head_dim=256` deterministic backward and
`LMDEPLOY_FP32_MAMBA_SSM_DTYPE=1` for GatedDeltaNet state parity.

```bash
export WORK_DIR=<work dir for this run>
export MODEL_PATH=${CI_SHARE_MODEL}/Qwen3.5-35B-A3B
export DATA_PATH=${CI_SHARE_DATA}/rl_vl_science_zerobench/train_meta.json
export EVAL_DATA_PATH=${CI_SHARE_DATA}/rl_vl_science_zerobench/eval_meta.json
export TRAINKIT_SRC=${CI_SHARE_DATA}/rl_vl_science_zerobench/code-snapshot-v7/trainkit/src
export XTUNER_USE_LMDEPLOY=1
export XTUNER_USE_FA3=0
export XTUNER_DETERMINISTIC=true
export LMDEPLOY_FP32_MAMBA_SSM_DTYPE=1

bash autotest/utils/ci_run_rl.sh \
    GPU \
    lmdeploy \
    autotest/config/rl_ppo_qwen35_35b_a3b_vl_colocate.py \
    "${MODEL_PATH}" \
    "${DATA_PATH}" \
    "${EVAL_DATA_PATH}"
```

Tracker: `$WORK_DIR/<timestamp>/logs/exp_tracking/tracker.jsonl`.

**Baseline**: `${CI_SHARE_BASELINE}/qwen3-5-rl-vl-lmdeploy-ppo-colocate/tracker.jsonl`
(16-step run 2026-12-29 on `origin/main` commit `1af7417ed` + LMDeploy `main` `ea381ed`, 8xH200). Key golden values:

| metric | value |
|---|---|
| `eval/accuracy` step 0 / step 16 | 0.4000 / 0.4900 (+9.0%) |
| `eval/science_vl/acc` step 0 / step 16 | 0.3600 / 0.4600 (+10.0%) |
| `eval/zerobench/acc` step 0 / step 16 | 0.4400 / 0.5200 (+8.0%) |
| `response/rewards/mean` (signed `[-1, +1]`, step 1 / peak / last) | 0.3281 / 0.5781 / 0.0625 |
| `response/response_len/mean` (mean over steps) | 2359.5 |
| `response/consumed_img_tokens` (mean / min–max per step) | 500,509 (372,336–614,928) |
| `mismatch/mismatch_k3_kl` (mean / max over steps) | 0.00046 / 0.00067 |
| `response/critic/value_loss` (step 1 -> last / mean) | 0.4946 -> 0.2936 (0.2801) |
| `memory/max_gpu_allocated_gb` / `memory/max_gpu_used_gb` | 39.73–50.44 GB / 61.26–62.21 GB |
| `memory/cgroup_used_gb` / `memory/driver_rss_gb` | 960.1–967.7 GB / 2.37–3.59 GB |
| `throughput/{e2e_effective,rollout,training}_tgs` (median) | 271.5 / 1187.9 / 384.5 tok/GPU/s |
| `time/step` (median) | ~211.6 s |

**Thresholds**:

| metric | method | threshold |
|---|---|---|
| `eval/accuracy` | absolute | < 0.05 (final eval row) |
| `eval/science_vl/acc` / `eval/zerobench/acc` | absolute | < 0.06 (final eval row) |
| `response/rewards/mean` / `response/raw_rewards/mean` | absolute | < 0.15 |
| `response/response_len/mean` | relative | < 25% |
| `response/consumed_img_tokens` | relative, aggregate p80 | < 25% |
| `mismatch/mismatch_k3_kl` | value, stepwise | < 0.001 |
| `response/critic/value_loss` | absolute, aggregate p80 | < 0.06 |
| `memory/max_gpu_allocated_gb` / `memory/max_gpu_used_gb` | relative (+ leak gradient check) | < 15% |
| `memory/cgroup_used_gb` / `memory/driver_rss_gb` | value (+ leak gradient check) | < 1050.0 GB / < 80.0 GB |
| `throughput/{e2e_effective,rollout,training}_tgs` | degradation, aggregate p80 | < 25% |
| `time/step` | relative, aggregate p80 | < 30% (machine-dependent, reference only) |

## 7. Interpreting results

- A metric drifting past threshold at **step 1 / first eval** points to initialization or config
  differences (weight mapping, seed, data order), not the training loop.
- A metric that **diverges gradually** points to the training loop (loss, advantage, KL, weight sync).
- `mismatch/mismatch_k3_kl` breach means train/inference inconsistency (logprob path, weight update,
  rollout backend) — check that first for GRPO failures.
- OPD `distill_kl` breach with healthy rewards points at the teacher path (teacher endpoints, sampled
  tokens, distillation loss); rewards-only drift points at rollout/judger, not distillation.
- For disk-resident Train-Teacher MOPD: a Step 2 crash with `Could not resolve the process group`
  means disk Teacher release destroyed cached `DeviceMesh` process groups; a `selected_mass` drop
  points at Teacher `PackSpec` / `position_layout` / `CompactTeacherTargets` masking bugs; monotonic
  GPU peak or Driver RSS growth from Step 2+ indicates a leaked model reference outside `with_model()`.

## 8. Report

Report per run: PASS/FAIL -> metric table (baseline vs current vs error vs threshold) -> tracker and log
paths -> commit under test -> suggested next step. Every number must point to a concrete tracker file;
mark inference vs measurement explicitly. If anything failed or looks abnormal, report immediately
rather than waiting to be asked.

## 9. Cleanup

`ray stop --force`
if a run died mid-flight, and keep the copied trackers/logs under the project directory for the record.
