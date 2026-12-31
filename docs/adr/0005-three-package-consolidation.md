---
status: accepted
---

# Three-Package Consolidation (`ops < module < model`) and 7-Rank Subpath Boundary Ratchet

We consolidate the transitional seven top-level peer packages (`ops_core`, `ops`, `module_core`, `module`, `model_core`, `model_hf`, `model_registry.py`, `model`) back into three canonical top-level packages under `xtuner/v1/`: `ops/`, `module/`, and `model/`, while preserving the exact 7-rank unidirectional dependency discipline via subpath rank resolution in `.dev_scripts/check_model_boundaries.py`:

```text
Rank 1: xtuner/v1/ops/{base.py, comm/**, tensor_parallel/**}
Rank 2: xtuner/v1/ops/**  (L1 op families, __init__.py)
Rank 3: xtuner/v1/module/{linear/**, grouped_linear/**, rms_norm/**, head/**, dispatcher/**, decoder_layer/**, rope/protocol.py}
Rank 4: xtuner/v1/module/**  (attention, router, residual, mtp, rope/rope.py, __init__.py)
Rank 5: xtuner/v1/model/core/**  (10 cohesive <1000L pure-domain modules)
Rank 6: xtuner/v1/model/hf/**  (shared HuggingFace Anti-Corruption Layer)
Rank 7: xtuner/v1/model/{registry.py, __init__.py, <family>/**}
```

At the same time, we de-fragment `xtuner/v1/model/core/` into 10 cohesive modules (`base.py`, `backbone.py`, `compose.py`, `fsdp.py`, `runtime_compile.py`, `moe_runtime.py`, `types.py`, `precision.py`, `outputs.py`, `stack_hooks.py`, every file strictly `< 1000` lines after `ruff format`), mirror the test layout under `tests/{ops/core, module/core, model/core, model/hf}/`, and unlock strict zero-HF cold start on `xtuner.v1.model.core`, `xtuner.v1.model`, and `xtuner.v1.model.registry`.

## Considered Options

- **Keep 7 top-level packages under `xtuner/v1/`**: easy directory-level boundary matching, but bloats the top-level package namespace (`ops_core`/`ops`, `module_core`/`module`, `model_core`/`model_hf`/`model`/`model_registry.py`), splits cohesive sub-packages across two roots, and keeps `model_core/` fragmented into 15 files including 20L–53L shell wrappers (`dense.py`, `moe.py`, `ports.py`, `vision_sp.py`, `checkpointing.py`/`compile_resolver.py`).
- **Drop internal rank enforcement and only check 3 coarse package ranks**: simpler boundary script, but loses the hard invariants separating pure core primitives (Ranks 1/3/5) from accelerator backends (Rank 2), horizontal component variants (Rank 4), and the HuggingFace Anti-Corruption Layer (Rank 6).

## Consequences

- **Conflict-free merges (DEC-4 & DEC-5)**:
  - `permuted_rows_of` and `routing_weights_by_row` move into zero-`.cuda` `xtuner/v1/ops/moe/protocol.py` (re-exported by `ops/moe/permute.py`, `ops/moe/__init__.py`, and `ops/__init__.py`) without clobbering the existing 296L `ops/moe/permute.py` or introducing `.cuda` cycles.
  - `WeightDequantizer` merges into Rank-1 `xtuner/v1/ops/base.py` (re-exported by `ops/quant/__init__.py` and `ops/__init__.py`), and `RoPEConfig`/`BaseRotaryEmbedding`/`DefaultRoPEConfig` move into `xtuner/v1/module/rope/protocol.py` explicitly registered at Rank 3 so Rank-5 `model/core` and Rank-4 `module/rope/rope.py` import it unidirectionally with zero cycles.
- **Zero-HF cold start**:
  - `xtuner/v1/model/__init__.py` defers `get_model_config_from_hf` into PEP 562 `__getattr__` alongside frozen model-family re-exports; top-level imports touch only `xtuner.v1.model.core`.
  - `xtuner/v1/model/registry.py` sinks `from xtuner.v1.model.hf.checkpoint_io import CheckpointIO` into `_load_raw_hf_config()`.
  - `xtuner/v1/loss/__init__.py` converts eager CUDA `LigerFusedLinearCrossEntropyLossWithWeights` import into PEP 562 `__getattr__` so importing `xtuner.v1.model.core` on GPU hosts does not transitively load `liger_kernel -> peft -> transformers -> safetensors`.
- **De-fragmented `model/core/` (DEC-6)**: `ports.py` merges into `base.py`, `dense.py` + `moe.py` merge into `backbone.py`, `vision_sp.py` merges into `compose.py`, `checkpointing.py` + `compile_resolver.py` merge into `runtime_compile.py`, and `fsdp_topology.py` renames to `fsdp.py`; all 10 non-`__init__` modules stay `< 1000L` after `ruff format --check` with zero circular imports.
- **Boundary ratchet & compatibility**: `R1`/`R9`/`R11`/`R12`/`R13`/`R14`/`R15`/`OPS-R1..R6`/`CORE-DEEP-1..2` enforce the 7-rank subpath DAG, lock the read-only core zone (`ops/{base,comm,tensor_parallel}`, Rank-3 `module/`, `model/{core,hf}`, `xtuner/_testing`, `tests/{ops/core,module/core,model/core,model/hf}`), ban any re-introduction of deleted `ops_core`/`module_core`/`model_core`/`model_hf`/`model_registry` names (`R15`), and preserve the 7 frozen external compatibility shims under `xtuner/v1/model/` (`dsv41-alignment-handoff` untouched).
