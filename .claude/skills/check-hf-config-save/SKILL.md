---
name: check-hf-config-save
description: Implement a missing XTuner Hugging Face config export from the official HF model when possible, then validate it against the installed Transformers round-trip and versioned inference-engine field contracts. Use when adding a model, when hf_config is missing or returns None, when changing from_hf/hf_config/save_hf, when reviewing config.json differences, or when debugging vLLM/SGLang checkpoint-load or inference failures. Also use for requests named check_hf_config_save.
---

# Check HF Config Save

## Overview

Ensure a model with an official built-in Transformers config has an inverse `from_hf <-> hf_config` mapping. If
missing, implement it in `xtuner/v1/model/<family>/` from the official HF model, then validate via
`xtuner._testing.check_hf_config_save` on public `from_hf -> config.save_hf`. Full checkpoint saving
(`model.save_hf`) belongs to `xtuner/v1/model/hf/checkpoint_io.py` (`CheckpointIO`/`ComposeCheckpointIO`), which
owns config writing, single-pass `TowerExportReport`/ `ExportedWeightReport` provenance, and scoped
`quantization_config` cleanup. Use canonical imports (`xtuner.v1.model.hf`, `xtuner.v1.model.core.types`);
`model/hf/` is read-only when onboarding.

Two save methods must not be confused:

- `config.save_hf(dir)` (`XTunerBaseModelConfig.save_hf` in
  `xtuner/v1/model/core/types.py`) only calls
  `config.hf_config.save_pretrained(dir)`; `check_hf_config_save` uses this path
  and raises `NotImplementedError` when `hf_config` is `None`.
- `model.save_hf(dir, save_dtype=...)` (`model = config.build()`, delegated to
  `CheckpointIO.save_hf`/`ComposeCheckpointIO.save_hf`) writes safetensors
  shards, index, and `config.json`, returning an export report; for
  `hf_config=None` models it still copies non-`.safetensors` source side files.

## Workflow

### 1. Fix scope and version matrix

1. Identify source HF model directory, XTuner config class, export path, and any
   engine/version named by the user or failure log.
2. Record exact versions for Python, Transformers, and installed engines; use the
   requested environment unless specified. For unspecified versions, look up the
   latest stable release from official PyPI/release pages and inspect that exact
   tag. Default audit targets: both vLLM and SGLang.
3. Distinguish executable runtime tests from static exact-tag source audits.

| Component | Version | How selected | Validation |
|---|---:|---|---|
| Transformers | exact | active environment | executable round-trip |
| vLLM | exact | user/log/latest official | runtime or exact-tag source audit |
| SGLang | exact | user/log/latest official | runtime or exact-tag source audit |

### 2. Implement a missing HF config export

Exercise the public conversion path first:

```python
from xtuner.v1.model.registry import get_model_config_from_hf

config = get_model_config_from_hf(SOURCE_HF_DIR)
exported_config = config.hf_config
```

- Built-in official Transformers config: implement `from_hf` + `hf_config`
  inverse and round-trip via `check_hf_config_save`.
- Remote-code-only model: keep `hf_config=None`, retain source path, test
  `model.save_hf(...)` side-file copying, and validate written `config.json` via
  raw JSON comparison + `export_hf_config_dict`.

For a built-in official config: read raw `config.json` (`load_raw_hf_config`) and resolve exact `model_type`,
`architectures`, revision, and official config class; never use third-party code as reference. Implement `from_hf`
with that official class (map needed fields, `getattr` only for optional versioned fields,
`RopeParametersConfig.from_hf_config` for RoPE). Implement `hf_config` as the inverse (not cached source object),
re-emitting every field consumed by `from_hf` plus raw vLLM/SGLang compatibility fields. Preserve official
`model_type`/architecture names; never substitute `PretrainedConfig`, duplicate the class, or return a dict. Verify
`isinstance(config.hf_config, OfficialConfig)` and `config.save_hf(...)`.

### 3. Raw config reading (`load_raw_hf_config`) and F2 export contracts

`CheckpointIO.load_raw_hf_config(source)` (also `from xtuner.v1.model.hf import load_raw_hf_config`) reads raw JSON
without `AutoConfig` loss: `Mapping` → deep copy; `os.PathLike` → file directly or `source/config.json`, never
`.strip()` on `Path`; `bytes` → UTF-8 JSON; `str` → outer whitespace stripped, `{` prefix parses JSON else path.
Non-`dict` JSON raises `ValueError`; bad types raise `TypeError`; unknown compatibility keys are preserved.
`xtuner/v1/model/registry.py` (`get_model_config_from_hf`) builds on it and supports root or
`text_config.model_type`; register Day-0 dispatch only via static `match` in `model/registry.py` (`R12`).

F2 export contracts:

- `CheckpointIO.save_hf` returns frozen `TowerExportReport` (`tower_name`,
  `config_scope`, `weight_map`, `quantized_keys`, `paired_scale_keys`, `dtypes`,
  `has_quantized_weights`) from the same single shard-writing pass; also stored
  on `checkpoint_io.last_export_report`.
- `ComposeCheckpointIO.save_hf` fans out `named_towers()` with each tower's
  `hf_save_prefix`/`config_scope`, rejects duplicate cross-tower HF keys, and
  merges reports into frozen `ExportedWeightReport`.
- `TowerSpec.config_scope` is `"text_config"` (language), `"vision_config"`
  (vision), `"root"` (projector/root), or `"audio_config"`; keep family
  `named_towers()` accurate.
- The scoped quantization cleanup step inside public `CheckpointIO.export_hf_config_dict`
  removes stale `quantization_config` from each scope only when associated towers report
  `has_quantized_weights == False` (`root`/`text_config` evaluated together when
  present). Retention uses real exported quantized dtypes and paired
  `(base_weight, companion_scale)` keys (`weight_dequantizer.companion_keys` +
  `.weight` suffix); never `.endswith(".scale")` (FP32 `hc_attn.scale` must not
  keep stale FP8 metadata).
- Prefer the public instance method `model.checkpoint_io.export_hf_config_dict(report=..., source_raw_config=...)`
  (`CheckpointIO.export_hf_config_dict` / `ComposeCheckpointIO.export_hf_config_dict`, defaulting to
  `last_export_report`/raw config). It returns a deep-copied dict with both the model's
  `XTunerBaseModelConfig.patch_hf_config_for_export(raw_cfg, report)` hook and F2 scoped cleanup applied.
  Family export hooks override public `patch_hf_config_for_export` (on the config class), not private helpers.
- During `model.save_hf`, the export path writes shards/config, applies
  `XTunerBaseModelConfig.patch_hf_config_for_export`, then last rewrites `config.json`
  with scoped cleanup. Model/family hooks must never write/strip
  `quantization_config` themselves (D16).

### 4. Establish the Transformers reference

Compare three raw JSON states: (1) source `config.json` via `load_raw_hf_config`; (2) direct load/save with active
Transformers version (serialized reference capturing forced defaults/`__post_init__`); (3) XTuner export through
public `get_model_config_from_hf`/`from_hf` and `save_hf` (config-level `config.save_hf`/`check_hf_config_save`;
full checkpoint `model.save_hf` + report + `export_hf_config_dict`). Do not use raw source-vs-export equality as
primary assertion; compare Transformers reference vs XTuner export and inspect official config
source/`__post_init__` differences (derived `head_dim`, generated `layer_types`, new defaults). Stale FP8
`quantization_config` removal in a non-quantized export scope is intentional F2; retain `quantization_config` when
the scope truly exported quantized weights/scales.

### 5. Audit inference-engine dependencies

For every changed/missing/newly defaulted/architecture-selecting field: search the exact engine tag (not arbitrary
installed or main-branch code); follow model registration, config access, module construction, and weight loader;
check aliases, `getattr` defaults, direct access, tensor name/shape conditions; classify use (parameter
registration; key/shape selection; topology/MoE routing; attention/RoPE; ignored/default-compatible); encode each
value-sensitive dependency as `HFConfigFieldDependency` with exact engine version, JSON pointer, expected value,
reason, and official permalink. Static inspection proves only dependency: run engine checkpoint-load smoke tests
when exact runtime/hardware is available (acquire GPU lock first), or report `exact-tag source audit`.

### 6. Add the model regression test

Add a public-path test in the family write scope (`tests/model/<family>/`; shared HF ACL fixes go to
`tests/model/hf/`, ask the human before editing `model/hf`):

```python
from xtuner._testing import HFConfigFieldDependency, check_hf_config_save
from xtuner.v1.model.registry import get_model_config_from_hf

config = get_model_config_from_hf(SOURCE_HF_DIR)
assert isinstance(config.hf_config, OFFICIAL_HF_CONFIG_CLASS)
report = check_hf_config_save(
    config, SOURCE_HF_DIR,
    engine_dependencies=(HFConfigFieldDependency(
        engine="vllm", version="<exact>", path="/<field>",
        expected="<value>", reason="<why>", source="<exact-tag permalink>",
    ),),
)
```

Use `allowed_export_differences={"/json/pointer": "specific reason"}` only for intentional differences not already
engine dependencies. For `hf_config=None` or full `model.save_hf` `config.json`, also test:

```python
from xtuner.v1.model.hf import load_raw_hf_config

model = config.build()
report = model.save_hf(out_dir, save_dtype=torch.bfloat16)
saved_cfg = load_raw_hf_config(out_dir)
assert model.checkpoint_io is not None
expected_cfg = model.checkpoint_io.export_hf_config_dict(
    report=report, source_raw_config=raw_source_cfg
)
```

`CheckpointIO.export_hf_config_dict` already invokes `config.patch_hf_config_for_export` internally on a
deep copy; assert its returned dict directly rather than re-invoking the hook a second time.

Assert scope quantization presence/absence follows `report.has_quantized_weights` and `TowerSpec.config_scope`, not
`.scale` suffixes or AutoConfig defaults.

### 7. Prove regression and report

Run the helper behavior tests and new model test in the pinned Transformers version (and any upgraded environment
requested); if the old broken export is available, show the helper catches original missing/extra paths; run
formatting and smallest relevant test suite. Report: `hf_config` existed/implemented from which official
class/revision (or correctly `None`); source-to-Transformers normalization; Transformers-to-XTuner differences;
engine dependencies with exact version/effect; executable vs source-only checks.

## Guardrails

- Compare raw JSON, not only `AutoConfig` attributes; unknown compatibility
  fields may disappear while engines still read them.
- Exercise public APIs and real conversion behavior; do not mock XTuner internals.
- Never replace the helper with a blanket expected-key list; never silently
  refresh an engine version without re-auditing exact source/permalink.
- HF semantic equivalence is not evidence of vLLM/SGLang compatibility.
- Do not set `hf_config=None` for a built-in official config to bypass
  reconstruction/round-trip failures.
- Never re-implement `quantization_config` cleanup with `.endswith(".scale")`,
  suffix lists in family code, or ad-hoc hooks — use public
  `model.checkpoint_io.export_hf_config_dict(...)` (which applies
  `config.patch_hf_config_for_export` and F2 cleanup) with
  `ExportedWeightReport`/`TowerExportReport` (`TowerSpec.config_scope`); never
  re-add `quantization_config` to match an FP8 source config.
- Use `load_raw_hf_config` for raw JSON reads; register Day-0 dispatch only via
  static `match` in `xtuner/v1/model/registry.py`.
- Import only canonical three-package paths, never legacy compat shims (`R15`);
  keep model-specific configs in `model/<family>/` (`R9`).

## Completion criteria

Complete only when the official config export path exists where it should, the public round-trip matches
Transformers, every audited engine contract is preserved, the regression test locks behavior on the public path,
and the report states exact official model revision and component versions.
