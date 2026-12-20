# NCP Dense 9B GPU Validation Report

- Date: 2026-12-19 / 2026-12-20
- Hardware: 16× H200 (2 nodes × 8 GPU), cluster `llmshare_temp`
- Runtime: Python 3.12.3, PyTorch `2.9.1+cu128`, CUDA 12.8,
  `transformers==5.17.0`, `flash-linear-attention==0.5.1` (`fla-core==0.5.1`),
  `tilelang==0.1.9`, flash-attn v3 (`flash_attn_interface`) and
  `causal_conv1d_cuda` available.
  Note: `pyproject.toml` pins `flash-linear-attention==0.5.2` and
  `tilelang==0.1.11`; this run used the cluster image overlay (0.5.1 / 0.1.9).
  Install validation should be repeated with the pinned versions before release.
- Entry points exercised: repository `run_8k.sh` and `run_sft.sh` launchers
  with the standard recipe configs; no legacy/internal wrapper was required.

## Summary

| Stage | Steps | Parallel | Global batch | Loss first | Loss tail mean | Loss last | Finite | Grad max | Step time median | Peak memory | HF export |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| 8K from scratch | 500 | SP1 | 32 | 15.497 | 1.882 | 1.883 | yes | 300.0 | 1.86 s | 114.6 GB | n/a (scratch) |
| 8K SFT smoke | 20 | SP1 | 16 | 18.806 | 11.819 | 11.699 | yes | 20.7 | 1.10 s | 81.5 GB | `hf-20`, max pos 8192, default RoPE |
| 64K SFT stage 1 | 50 | SP8 | 2 | 18.761 | 11.519 | 11.143 | yes | 21.5 | 1.60 s | 39.5 GB | `hf-50`, max pos 65536, YaRN×8 |
| 256K SFT stage 2 | 100 | SP16 | 4 | 13.133 | 9.391 | 8.971 | yes | 13.7 | 14.63 s | 83.0 GB | `hf-100`, max pos 262144, YaRN×32 |
| 256K SFT stage 2 | 100 | SP8 | 4 | 13.133 | 9.391 | 8.971 | yes | 14.5 | 10.69 s | 131.4 GB | `hf-100`, max pos 262144, YaRN×32 |

All stage trackers were finite; no crash or traceback occurred in any log.
Peak memory is the per-rank max reported by `memory/max_memory_GB`. First-step
times (not shown) include `torch.compile` warmup: 242 s (8K), 319 s (64K),
292 s (256K SP16), 209 s (256K SP8).

## 256K SP16 vs SP8 numeric agreement

Both runs used the same stage-1 HF export, the same packed 256K dataset, the
same seed (42) and identical global batch size (`GLOBAL_BATCH_SIZE=4`), so the
comparison isolates the sequence-parallel layout:

- common steps: 100
- first-step loss difference: `5.25e-5`
- mean absolute loss difference: `1.00e-3`
- last-step loss difference: `6.12e-4`
- max absolute loss difference: `9.78e-3`

SP8 trades memory for throughput: 131.4 GB peak and ~10.7 s/step versus
83.0 GB and ~14.6 s/step for SP16.

## HF export checks

Every SFT smoke run produced a valid HF export directory containing
`model.safetensors.index.json`, the custom config/model code
(`modeling_ncp_dense_9b_v2.py` with the `NCP_YARN_EXPORT_V1` marker) and
`model_type == "ncp_dense_9b_v3"`:

| Export | `max_position_embeddings` | `rope_type` | `factor` |
|---|---:|---|---:|
| 8K SFT `hf-20` | 8192 | default | — |
| 64K stage 1 `hf-50` | 65536 | yarn | 8 |
| 256K SP16/SP8 `hf-100` | 262144 | yarn | 32 |

The 64K export was successfully consumed by the 256K stage-2 recipe without
`DIRECT_STAGE2`, validating the stage-1 → stage-2 inheritance contract.

## Data and model artifacts used

- 8K / 64K packed datasets were generated with the shipped
  `xtuner.v1.datasets.ncp_pack` CLI/tool from pre-tokenized source documents,
  including multi-document rows, per-document position resets, cross-document
  loss masking and prompt-prefix masks for SFT.
- 256K used an existing real packed dataset in the
  `conceptlm_offline_packed_numeric_npy` schema; strict schema validation passed
  for all four packed datasets.
- The validation base checkpoint is a renamed synthetic fixture
  (`model_type=ncp_dense_9b_v3`) with `model.concept_vq_pred_norm.weight` added
  to match the 961-parameter model contract. Production base checkpoint and HF
  remote code remain algorithm-side release artifacts and were not part of this
  code-side validation.

## CPU / tooling checks

- 82 CPU tests passed (`tests/datasets`, `tests/model/test_ncp_dense_9b_config.py`,
  `tests/model/test_ncp_yarn_hf_export.py`, `tests/utils/test_ncp_dense_9b_*.py`).
- `ncp_pack` CLI round-trip and `training_guard.py make-warmup-plan` smoke checks
  passed.
- `pip install --no-index --no-build-isolation --no-deps -e .` failed inside the
  cluster image because `hatchling` is not installed; this is a packaging image
  gap, not a recipe failure. Repeat the install check in a clean environment
  with build dependencies before release.

## Remaining release gates

1. Re-run this validation (or a CI GPU smoke) with an official NCP Dense 9B base
   checkpoint and the pinned `flash-linear-attention==0.5.2` /
   `tilelang==0.1.11` environment.
2. Wire the 8K and 64K→256K smoke cases into GPU CI/autotest.
