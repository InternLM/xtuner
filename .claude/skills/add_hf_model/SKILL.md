---
name: add_hf_model
description: >
  Add support for a HuggingFace model in XTuner so it can be trained with the
  full set of parallelism strategies and optimization switches. The user can
  provide a HuggingFace Hub repo id, a local model directory, or a model family
  already supported by `transformers`. This skill walks through the full path
  in the Stage 2 three-package layout (`ops < module < model` with a 7-rank
  subpath DAG): locating the reference implementation, classifying the model,
  building a self-contained flattened `xtuner/v1/model/<family>/` package
  (reusing read-only `ops`, `module`, `model/core`, `model/hf` seams),
  registering only in static-match `xtuner/v1/model/registry.py`, and validating
  via Option A two-tier conformance (strict mounted-disk F3 in
  `tests/model/<family>/test_conformance.py`) before enabling parallelism and
  training optimizations.
---

# Add a HuggingFace model to XTuner

Port a HuggingFace model into XTuner with correct training behavior. Four model
classes are covered: **Dense LLM**, **MoE LLM**, **VLM / compose model**, and
**`trust_remote_code` model**. Read the cited code and package `README.md` files
before writing your own.

Core separation:

- **What the model is**: `*Config` inside `xtuner/v1/model/<family>/`.
- **What it computes**: `TransformerBackbone` / `Dense` / `MoE` /
  `BaseComposeModel` from `model/core`, or a `DecoderLayerContract` custom
  frontier layer inside `model/<family>/`.
- **How weights map to HF safetensors**: `StandardHFWeightAdapter` + `MTPKeyRule`
  in `model/hf/adapter.py`, bound via `bind_hf_checkpoint_io` /
  `bind_compose_checkpoint_io`.
- **Never** add `if model_name == "..."` branches to `model/core`, `model/hf`,
  `module`, or `ops`. All new code stays inside `model/<family>/` plus the two
  write-zone registrations below (`tests/model/<family>/test_conformance.py` and
  `xtuner/v1/model/registry.py`).

## 0. Locate the source code

1. Find the exact HF reference implementation and note its `model_type`. For
   remote-code models read `modeling_*.py` directly; for weights-only inputs
   confirm the target environment and locate the matching class in installed
   `transformers`. If neither exists, stop and ask the user.
2. Confirm weights are training-suitable (at least BF16); flag FP8/INT4-only
   checkpoints to the user.
3. Read raw `config.json` with `CheckpointIO.load_raw_hf_config(path)` from
   `xtuner.v1.model.hf` — it works for Day-0 `model_type` values unknown to the
   installed `transformers`:
   ```python
   from xtuner.v1.model.hf import load_raw_hf_config

   raw_cfg = load_raw_hf_config(path)
   model_type = raw_cfg.get("model_type") or raw_cfg["text_config"]["model_type"]
   architectures = raw_cfg.get("architectures")
   ```
   Do not rely on `AutoConfig` for registration; preserve raw compatibility keys
   consumed by inference engines.

## 1. Three-package 7-rank subpath DAG and write scope

Stage 2 has three top-level packages (`xtuner/v1/{ops,module,model}/`) enforced
by a strict 7-rank subpath unidirectional DAG (`R1`, checked at module scope AND
in function bodies, zero allowlist):

```text
ops/{base,comm,tensor_parallel}(1) < ops/**(2)
  < module/{linear,grouped_linear,rms_norm,head,dispatcher,decoder_layer,rope/protocol}(3)
  < module/**(4) < model/core/**(5) < model/hf/**(6) < model/{registry,__init__,<family>/**}(7)
```

Rank `i` may only import Rank `j <= i`. Read `xtuner/v1/model/README.md`,
`model/core/README.md`, `model/hf/README.md`, `module/README.md`, and
`ops/README.md` before coding.

- **Read-only core zone (0 lines modified for a new model):**
  `xtuner/v1/ops/{base.py,comm/**,tensor_parallel/**}`,
  Rank-3 `xtuner/v1/module/{linear,grouped_linear,rms_norm,head,dispatcher,decoder_layer,rope/protocol.py}`,
  `xtuner/v1/model/{core,hf}/**`,
  `xtuner/_testing/**`, and mirrored core tests
  `tests/{ops/core,module/core,model/core,model/hf}/**`.
  Also frozen: `xtuner/v1/model/__init__.py` (its `__all__` is frozen to the
  47 released entries (33 family + 14 core); `model_mapping` lives outside `__all__` as an external
  compatibility mapping and must not be extended for new models),
  `xtuner/v1/ops/__init__.py` (static exports, zero `__getattr__`), and the
  synthetic rollout tests `tests/model/test_synthetic_{text,vlm}_models.py`.
- **Mandatory write scope:**
  - `xtuner/v1/model/<family>/**` — self-contained family package.
  - `tests/model/<family>/test_conformance.py` — Tier 2 strict mounted-disk F3
    `ModelConformanceSpec` / `ModelConformanceSuite` slice.
  - `xtuner/v1/model/registry.py` — add one static `match model_type:` branch.
  - Optional smoke deliverable: `ci/config/<name>.py` + design doc under
    `docs/design/`.
- **Cross-family reuse inside Rank 7:** only public Config/Model imports along
  audited edges (`qwen3_5 -> qwen3_vl`, `intern_s1 -> qwen3`,
  `internvl -> intern_s1 & qwen3`, `qwen3_vl` text configs reusing `qwen3`).
  Importing another family's private `model/<family_b>/ops/` is forbidden (`R3`);
  promote an op to L1 `ops/` only when a second family genuinely reuses it.
- **Canonical imports only (`R15`):** import from the three canonical packages
  (`xtuner.v1.model.core.*`, `xtuner.v1.model.hf.*`, `xtuner.v1.module.*`,
  `xtuner.v1.ops.*`, or `xtuner.v1.model.<family>.*`). Concrete family configs
  must come from `xtuner.v1.model.<family>` — never `from xtuner.v1.model import
  <FamilyConfig>` in `xtuner/` or anywhere under `tests/` (checked across all
  of `tests/`). Never import legacy compatibility shims or deleted top-level
  names; `model/{dense,moe,compose}/**` are pure re-export shims (`R13`). Never
  create new shim files (`R15` frozen allowlist).

## 2. Choose the reference implementation

Read the real implementation before writing code. **For onboarding any new VLM,
`xtuner/v1/model/deepseek_v41/` is the sole standard reference template**: follow
its package layout (`__init__.py`/`config.py`/`text.py`/`vision.py`/`modeling.py`),
Config split (`XTunerBaseModelConfig` + tower configs), Compose `TowerSpec`
declarations, `from_hf`/`hf_config` round-trip, and `model/deepseek_v41/README.md`.
Do not copy legacy hand-written VisionSP from the five existing VLMs.

| Your model is… | Reference |
| --- | --- |
| New VLM / compose model (sole standard template) | `xtuner/v1/model/deepseek_v41/` |
| Dense LLM | `xtuner/v1/model/qwen2/` or `xtuner/v1/model/qwen3/dense.py` |
| MoE LLM (greedy router) | `xtuner/v1/model/qwen3/moe.py` |
| MoE with MLA + aux-loss-free router | `xtuner/v1/model/deepseek_v3/` |
| MoE with weight-layout / L2 ops | `xtuner/v1/model/gpt_oss/` |
| MLA + cross-layer indexer topk reuse | `xtuner/v1/model/glm52/` |
| NoPE + mHC + KPool | `xtuner/v1/model/glm53/` |

## 3. Build the family package

1. **Config (`config.py`)**: Pydantic `ConfigDict(extra="forbid")`; inherit
   `XTunerBaseModelConfig`. Implement `from_hf` from the official HF config and
   `hf_config` as the inverse (preserve raw engine-critical fields; see
   `$check-hf-config-save`). Use `RopeParametersConfig.from_hf_config` for RoPE.
   For VLMs declare `text_config`, `vision_config`, `projector_config` and
   `named_towers()` `TowerSpec.config_scope` accurately.
2. **Model (`modeling.py`, `text.py`, `vision.py`, `projector.py`)**:
   - Inherit `Dense`/`MoE` (`model/core`) or `BaseComposeModel`
     (`model/core/compose.py`). `BaseModel` only holds
     `_checkpoint_io: CheckpointService | None` (`CheckpointService(ABC)`).
   - Standard decoder layers reuse `StandardDecoderLayer(DecoderLayerContract)`
     (Rank-3 `module/decoder_layer/`) with `DenseMLP` / `MoEFFN`; non-standard
     frontier layers (CSA², `SinglePassHC`, Engram) compose primitives inside
     `model/<family>/` and never enter `module/`.
   - Attention variants live in `module/attention/` (`MHAConfig`, `MLAConfig`,
     `GatedDeltaNetConfig`, `KDAConfig`); model-private frontier attention such as
     `CSA2Config` lives in `xtuner/v1/model/deepseek_v41/csa2/config.py`; routers in
     `module/router/` (`GreedyRouterConfig`, `NoAuxRouterConfig`). Model-private
     router bias uses `MoEFFN(gate_override=...)`.
   - Draft/MTP heads implement `DraftHead(nn.Module, ABC)` (`forward_draft`,
     `get_draft_head`); key mapping is declared via `MTPKeyRule`.
   - Cross-layer state goes through `StackHooks` with non-tensor `StaticMeta`
     plus pure-tensor `NamedTuple` carry; private per-token flags belong in
     `seq_ctx.extras` (`ContextExtra`), never top-level `SequenceContext` fields.
3. **HF checkpoint binding**: construct `StandardHFWeightAdapter` (prefix,
   `expert_layout` including `per_expert_split`/`stacked_3d_gate_up_down`/
   `stacked_3d_in_out`, `mtp_rule`, rewrites) and bind in `__init__`:
   ```python
   from xtuner.v1.model.hf import bind_hf_checkpoint_io

   io = bind_hf_checkpoint_io(self, adapter=adapter)
   super().__init__(config, checkpoint_io=io)
   ```
   For compose models bind `ComposeCheckpointIO` and implement `named_towers()`
   with accurate `config_scope`. `save_hf`/`from_hf`/`prepare_hf` strict paths and
   index bijection checks are provided by `model/hf`; do not hand-roll key
   rewriting in `forward`.
4. **Private L2 ops**: place under `model/<family>/ops/` with `OptionalDep` and
   static `match` resolver (`resolve_*_op`); private JIT leaves (`_*.py`,
   `*_kernels/`, `triton_kernels/`) are imported only inside functions (`R4`).
   No `OP_REGISTRY` / `@register_op` (`OPS-R5`), no try/except ImportError
   wrapping internal imports (`OPS-R3`). Each L2 package's anchored
   `OpConformanceSpec` lives in `tests/model/<family>/test_op_conformance*.py`
   (while L1 specs live in `tests/ops/test_op_conformance_*.py`; `OPS-R6`).
5. **Register (`xtuner/v1/model/registry.py`)**: add only a branch inside
   `resolve_model_config_cls`:
   ```python
   case "your_model_type":
       from xtuner.v1.model.your_family import YourFamilyConfig

       return YourFamilyConfig
   ```
   Never add module-scope family imports, `AutoConfig`,
   `importlib.import_module`, `pydoc.locate`, or string reflection (`R12`). Never
   edit `model/__init__.py`.

## 4. Conformance and parity tests

Put test code under `tests/model/<family>/`. Option A two-tier structure:

1. **Tier 2 strict mounted-disk F3** `tests/model/<family>/test_conformance.py`:
   declare `ModelConformanceSpec` and subclass `ModelConformanceSuite`
   (`xtuner/_testing/model_conformance.py`, 13 inherited `test_*` gates,
   `@pytest.mark.mounted_conformance`). Rules (`R14`):
   - Mandatory non-empty `hf_checkpoint_env_var`; rename/register path in
     `ci/scripts/CI_ENV.sh` when shipping CI mounted tests.
   - Suite discovery integrity: every `ModelConformanceSuite` subclass must be
     named `Test*`, define `SPEC` in its class body, and never set
     `__test__ = False` (`R14`).
   - Zero `pytest.skip`, `pytest.xfail`, `pytest.mark.skip*`, or `SkipTest`;
     unsupported capabilities use explicit `supports_*=False` assertions.
   - MoE families must enable `supports_ep` (no `supports_ep=False`); any
     `waivers` entry must be approved in `.dev_scripts/_model_boundary_constants.py`
     `APPROVED_D_WAIVERS` (never waive `M1`/`DCP`/`FSDP2_HYGIENE` or both
     `M2`+`M3`).
   - `M1` and `DCP` are mandatory core gates; write-zone escape-hatch kwargs
     (`m2_check_fn`, `m3_check_fn`, `dcp_check_fn`, `supports_hf_roundtrip`,
     `supports_dcp_roundtrip`) are removed and forbidden on `ModelConformanceSpec`.
   - Disk checkpoint verification (`config.json` + all safetensors shards),
     independent two-sided load, M1 save/load/source-checkpoint parity (any
     `m1_source_conversion_exempt_keys` entry must be pre-approved in
     `APPROVED_M1_EXEMPT_KEYS` in `.dev_scripts/_model_boundary_constants.py`),
     M2 native unpatched HF twin parity (VLM twins in FP32; `patch_hf_mode` removed), and
     M3 hardened 2-rank FSDP2 (`world_size>=2`, `FSDPModule`/DTensor, `train()`, `XTUNER_HF_IMPL=false`,
     finite non-zero probe grads on both sides; unsharded/eval fails fast).
   - Public `CheckpointIO.export_hf_config_dict` runs `XTunerBaseModelConfig.patch_hf_config_for_export` before `config.json` write; configs build modules via `XXXConfig.build()`.
   - Never import `SyntheticModelConformanceSuite as ModelConformanceSuite` (`R14`).
2. **Baseline / synthetic tests**: extend `DeterministicDDPTestCase`
   (`xtuner._testing`). For meta-friendly single-layer parity use:
   - `with self.hf_impl():` — sets/restores `XTUNER_HF_IMPL=true`; build the
     XTuner model inside the block.
   - `self.materialize_submodule(model, submodule, loader)` — for a meta model,
     materializes and loads only that submodule (e.g. one decoder layer + norm +
     `lm_head`) to keep large-model tests memory-light. Use the real method name
     `materialize_submodule` (not an invented wrapper).
   - `self.load_params_from_hf(module, loader)` / `self.xtuner_ckpt_key(model, name)`.
   - `HFCheckpointLoader` reads only the needed shard.

```python
from xtuner.v1.model.registry import get_model_config_from_hf

with torch.device("meta"):
    cfg = get_model_config_from_hf(hf_model_path)
    cfg.compile_cfg = False
    model = cfg.build()

model.fully_shard(fsdp_config=FSDPConfig(cpu_offload=False))
model.from_hf(hf_model_path)
```

Required coverage:

- **Per-layer bitwise parity** (all scales): XTuner layer vs standalone HF layer,
  eager both sides (`XTUNER_HF_IMPL=true` + `XTUNER_DETERMINISTIC=true`), assert
  output + loss + `dL/dx` bitwise forward and backward.
- **Whole-model parity** (small/medium): end-to-end vs HF eager; for VLM use an
  image prompt covering vision + projector + text.
- **HF save/load round-trip**: `save_hf` -> `from_hf` -> `save_hf` byte-equal;
  FP32-pinned params stay FP32 on disk; `config.json` round-trip checked per
  `$check-hf-config-save`.
- **Parallelism / optimization matrix**: SP, EP, dp2ep, Domino microbatch parity,
  activation checkpointing carry grads, FSDP2 non-dataclass hygiene,
  `torch.compile`, RL `WeightIterator` parity when applicable.
- **No test-side monkeypatches** papering over production forward bugs; fix
  production code and test the public API.

## 5. Checkpoint paths and test data

- Read paths from env vars; never hardcode personal directories.
  `ModelConformanceSpec.hf_checkpoint_env_var` names the variable directly;
  add missing env vars to `ci/scripts/CI_ENV.sh`.
- Report test duration with `pytest --durations=0`; keep tests minimal and
  deterministic.
- If a model has no built-in HF config class (remote code only), keep
  `hf_config=None` and rely on source side-file copying in `model.save_hf`;
  validate with `$check-hf-config-save`.

## 6. Verification gates

Run all of the following before committing (use repo default Python/lmdeploy
environment):

```bash
python .dev_scripts/check_model_boundaries.py
python .dev_scripts/check_agent_boundaries.py
ruff check xtuner/v1/model/<family> xtuner/v1/model/registry.py tests/model/<family>
ruff format --check xtuner/v1/model/<family> xtuner/v1/model/registry.py tests/model/<family>
.dev_scripts/mypy_entrypoint.sh
python .dev_scripts/test_pydantic.py
pytest tests/model/<family>/ tests/model/test_boundaries_*.py --durations=0
# For new-model PRs, verify no read-only core zone was touched:
python .dev_scripts/check_model_boundaries.py --check-new-model-diff <base_ref>
```

Report: model type, created family files, registry branch, adapter/layout,
conformance env var and `ModelConformanceSpec` capabilities/waivers, and exact
test/mypy/boundary results. Do not push; commit cleanly with zero watermarks.
