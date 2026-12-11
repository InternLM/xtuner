# HF model normalization

XTuner provides a standalone conversion entry point for turning training
checkpoints that already have HF tensor names into standard HF shard layouts.
It does not upload models or run inference validation.

## BF16/FP16 repack

```bash
bash xtuner/tools/model_normalize/run_model_normalize.sh repack \
  --source /path/to/source \
  --output /path/to/output \
  --shard-size-gb 4
```

All tensors, including MTP tensors, are retained. Non-weight files such as
`config.json`, tokenizer files, chat templates, and an existing
`generation_config.json` are copied from the source.

## Base-model assets (LICENSE + generation_config)

Both `repack` and `to-fp8` accept `--base-model-dir <dir>`, a directory of
user-supplied release assets applied *after* conversion completes:

- `generation_config.json` (if present) is copied verbatim into the output,
  overwriting any existing file (the overwrite is logged).
- `LICENSE` (if present) is copied into the output with its Copyright line
  rewritten to the fixed string `Copyright 2025-2026 Shanghai AI Laboratory`;
  the rest of the license text (e.g. the MIT permission grant) is left
  untouched. An existing output `LICENSE` is overwritten (logged). If no
  Copyright line is found, the file is written unchanged with a warning.

When `--base-model-dir` is omitted, conversion behavior is unchanged. A
source-supplied `generation_config.json` remains in the output as-is.

## Reference dtype alignment

`repack` and `to-fp8` accept `--dtype-map <json>`, a JSON object mapping tensor
names to dtypes (`{"model.language_model.layers.0.linear_attn.norm.weight": "BF16"}`;
`[dtype, shape]` values are accepted too). Tensors whose entry names a real
float dtype (`BF16`, `F16`, `F32`) are cast to it; FP8 targets and entries for
absent tensors are ignored. Quantized weights are left to the converter, while
entries for generated `*_scale_inv` tensors control their final storage dtype.
Scale casts occur after computing FP8 weights, never before division.
Use it when a training export stores some weights in a wider
dtype than the released reference model, so the product matches the reference
on storage dtype as well as on keys and shapes.

## FP8 conversion

For a reference-guided conversion:

```bash
bash xtuner/tools/model_normalize/run_model_normalize.sh to-fp8 \
  --source /path/to/bf16 \
  --output /path/to/fp8 \
  --reference /path/to/reference-fp8 \
  --max-save-workers 4
```

Without a reference, the heuristic policy must be explicit:

```bash
python -m xtuner.tools.model_normalize to-fp8 \
  --source /path/to/bf16 --output /path/to/fp8 --policy heuristic
```

FP8 conversion requires CUDA. Save workers are bounded so conversion and disk
writes can overlap without submitting an unbounded number of shard writes.

By default `to-fp8` uses round-to-nearest (`--rounding rtn`). Passing
`--rounding sr` enables unbiased stochastic rounding between adjacent
representable FP8 values while keeping the block scales, format, and
`quantization_config` identical to RTN. Per-tensor seeds are derived
deterministically from `crc32(tensor_name) + sr_seed` (configurable via
`--sr-seed`, default `0`). Stochastic rounding is opt-in and intended for
models fine-tuned with small weight updates from an FP8-grid base where RTN
would snap updates back to the base grid; it is not a general replacement for
native BF16 bases.

## Qwen3.8 27B

`examples/run_qwen38_27b.sh {bf16|fp8|fp8-sr|all}` provides an explicit-reference
entry point for `Qwen/Qwen3.8-27B` and `Qwen/Qwen3.8-27B-FP8`. This dense
vision-language model uses the `qwen3_5` architecture, 64 language layers,
hidden size 5120, and one MTP layer. Confirm these against the training export.

```bash
SOURCE_DIR=/path/to/hf-training-export \
OUTPUT_ROOT=/path/to/separate-release-directory \
REFERENCE_DIR=/path/to/verified-fp8-reference \
SHARD_SIZE_GB=4 \
bash xtuner/tools/model_normalize/examples/run_qwen38_27b.sh all
```

The shard size above is illustrative, not an official shard-count match.
`SHARD_SIZE_GB` defaults to 4 GiB. Products are written to
`OUTPUT_ROOT/hf_bf16`, `OUTPUT_ROOT/hf_fp8` (RTN), and `OUTPUT_ROOT/hf_fp8_sr`
(stochastic rounding). `all` generates all three products in sequence. The
wrapper does not overwrite existing products and does not fall back to
heuristic quantization.

FP8 requires both the reference index and config, without downloading its
weights. `BLOCK_SIZE` defaults to 128 and must match the verified reference's
square `weight_block_size`; `MAX_SAVE_WORKERS` defaults to 4; `SR_SEED`
defaults to `0` (used by `fp8-sr` and `all`). The existing
converter emits E4M3FN weights. This wrapper selects
`--scale-compute-dtype float32`: scales are computed in FP32, weights are divided by the unrounded
FP32 scales, and scales are then stored as BF16 using `DTYPE_MAP`. The wrapper loads the bundled Qwen3.8-27B FP8 dtype map by default. Set
`DTYPE_MAP` to override it with another local map. The same
map can be used for both modes because repack ignores FP8 targets and absent
scale entries. This also aligns the training export's 96 F32 `A_log`/norm
tensors to BF16. The generic CLI keeps `float64` scale computation as its default
for compatibility with previously validated releases. `BASE_MODEL_DIR` retains
the asset override behavior described above, including the license copyright rewrite.

Before conversion, verify that the source contains unquantized weights and an
unquantized config. Repack does not dequantize weights or remove a source
`quantization_config`. Check source/reference tensor names, MTP coverage,
shapes, and the exact set selected by `*_scale_inv`, then run a two-shard smoke
conversion. Before release, check base keys, quantized keys, sampled FP8 values
and scales, config, per-key storage dtype/shape, and index `total_size` against
the agreed reference. Matching shard counts alone does not establish parity.

### Validated release structure

Validation on an XTuner Qwen3.8-27B training export used the fixed official
[BF16 revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
and [FP8 revision](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81).
With 4 GiB output shards:

| Product | Tensor keys | Output shards | Tensor bytes |
| --- | ---: | ---: | ---: |
| BF16 | 1,199 | 14 | 55,562,855,904 |
| FP8 | 1,606 | 8 | 30,866,663,264 |

All tensor names, dtypes, shapes, and model configs match the respective
reference. The FP8 product quantizes exactly 407 weights, including seven MTP
projections. Its official index omits `metadata.total_size`, so the FP8 byte
baseline is the sum of tensor data offsets across all official shard headers.
The BF16 byte count also matches its official index metadata. Output shard
boundaries differ from the reference, as expected from repacking.

Numerical validation has two distinct parts:

- Seventeen official BF16/FP8 block-row pairs, covering 14,680,064 weight
  elements across linear attention, full attention, MLP, and MTP, reproduce
  exactly with FP32 scale computation followed by BF16 scale storage.
- For the training export, all 1,199 BF16 tensors equal their source values
  after the requested dtype casts. All 407 FP8 weights and scales equal an
  independent implementation of the established block formula; the remaining
  792 tensors equal their source values after dtype casts.

The full release gate passed 29 checks and the CLI regression suite passed 17
tests on an H200. These checks establish conversion correctness; they do not
claim that fine-tuned weights equal the official pretrained weights, or replace
inference/quality evaluation of the training checkpoint.

## MTP and output safety

The tool has no option that drops MTP. Repack and FP8 conversion preserve the
complete tensor key set and the source MTP configuration. Source and output
directories must differ, and a non-empty output is not overwritten unless
`--overwrite` is passed.

The tool intentionally does not run a full-model validation or SHA256 scan.
Those checks remain optional release-side operations.
