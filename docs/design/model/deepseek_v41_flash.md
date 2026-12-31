# DeepSeek-V4.1-Flash (text backbone) integration design

Status: the reference path is in place, and so is the GPU part of stage 2
that one node can check: the attention runs on the FlashMLA and cuDNN kernels
with the sink, the training entry runs on one GPU and on eight, with and
without expert parallelism, the released quantized weights load, the Engram
tables are split by rows over the ranks, and fifteen layers of the release
load strictly and run a forward that is checked layer by layer. The first
layers agree with AutoModel in FP32 on the released weights, and in BF16 on
eight GPUs at the first update and over twenty (the loss within 1.1e-4
relative, the gradient norm within 1.2e-3; §4). Not done: the whole release,
which does not fit one node; see §4.

## 1. What the model is

Only the text backbone is integrated. The vision tower, the aligner, the DSpark
draft layers and the MTP module of the released checkpoint are out of scope.

- 40 layers: 20 causal-encoder layers followed by 20 decoder layers, hidden 5120.
- Attention (CSA²): 64 heads of width 512, one shared 512-wide K/V per token,
  query LoRA rank 1280, output LoRA rank 1024 with 8 block-diagonal groups, a
  sliding window of 128, one attention-sink logit per head.
- Compression schedule `compress_ratios = [0, 0] + [2] * 18 + [1] * 20` (the
  three trailing zeros of the released config belong to the draft layers). Main
  KV is produced by layers 2, 8, 14 and 20; the selection is produced by layers
  2, 8, 14, 20, 24, 28, 32 and 36. A layer that owns neither reuses both.
- The indexer is frozen: 32 heads of width 128, top-512 keys, and a hierarchical
  candidate pool built from layer 20 on.
- Rotation: one rotation per layer on the last 64 channels. A compressed layer
  uses `compress_rope_theta = 160000` with the YaRN frequency scaling, for its
  queries, window KV, main KV and indexer alike. A window-only layer uses
  `rope_theta = 10000` without scaling.
- Cache quantization is simulated in the forward pass with a straight-through
  gradient: FP8 in blocks of 32 for the window KV, MXFP4 in blocks of 32 for the
  indexer queries and keys, NVFP4 in blocks of 16 for the main KV.
- MoE: 384 routed experts and 1 shared expert, top-6, `sqrtsoftplus` scores with
  the noaux-TC bias, routed scaling 1.5, SwiGLU limit 10.
- Single-pass mHC with 4 residual streams: 20 Sinkhorn rounds, and the `pre`
  weights of a site are the ones the next site collapses with.
- Engram at layers 1 and 14, hashed with the checkpoint's fast tokenizer.
- FP32 language-model head.

## 2. Reuse map — what already exists

| Need | Existing on `main` | How it is used |
| --- | --- | --- |
| Cross-layer state | `MoE` `StackHooks` on `_decoder_stack` / `_micro_batch_decoder_stack` | `DeepseekV41StackHooks` hands `pre_mix` and rebuilt `csa2_state` to each layer via `layer_kwargs` and collects them in `after_layer`; `hc_collapse` runs in `after_stack` before `norm` |
| Custom layer | composed `DeepseekV41DecoderLayer` (`self.mlp = MoEFFN`, `attn_hc`/`ffn_hc = SinglePassHC`) | `MoEFFN.execute` drives `_pre_site` / `_moe_post` for single tensors and Domino micro-batches; `DeepseekV41Gate` sits in `self.mlp` via `gate_override` |
| mHC write-back | `module/decoder_layer/mhc.py::hc_post` via `SinglePassHC.post` | reused for both sites (`reference.hc_post` in `reference_numerics`) |
| mHC coefficients | `residual_connector.py::hc_coefficients` + `mhc.py::sinkhorn_normalize` | `SinglePassHC` follows V4.1's single-pass order with `incoming_pre` handoff; parameters `attn_hc.{fn,base,scale}` / `ffn_hc.{fn,base,scale}` map to released `hc_attn_*` / `hc_ffn_*` keys |
| Router | `module/router/noaux_router.py` | `router_bias_update_speed=0` keeps `e_score_correction_bias` frozen; `"sqrtsoftplus"` was added to the scoring functions |
| FP32 under FSDP | `fp32_param_names` | pins the six mHC tensors, the sink and the compressor weights |
| Activation checkpointing | `model/utils/checkpointing.py` | used as is; `CSA2State` is registered as a pytree node (§7) |
| No checkpoint writing | `TrainerConfig(debug_skip_save=True)` | the smoke test and the single-node example; the SFT example saves DCP checkpoints like the repository's other examples unless `DEBUG_SKIP_SAVE` is set and exports nothing in the Huggingface format unless `HF_INTERVAL` is positive (§3.10) |

## 3. New code

### 3.1 `xtuner/v1/ops/kv_cache_quant.py`

`quantize_cache(values, format=..., block_size=...)`: FP8, MXFP4 and NVFP4
quantize/dequantize with a straight-through gradient.

### 3.2 `xtuner/v1/module/attention/csa2/`

| File | Contents |
| --- | --- |
| `config.py` | `CSA2Config`; `build()` makes one layer of the schedule |
| `rope.py` | `rope_angles`, `apply_tail_rope` (the last `qk_rope_head_dim` channels, adjacent pairs) |
| `compressor.py` | the pooled main-KV projection, FP32 |
| `indexer.py` | scores, candidate blocks, top-k, and the frozen `CSA2Indexer` |
| `sparse.py` | slot planning and the gathered sparse attention with the sink, in torch and on the FlashMLA and cuDNN kernels (§3.9) |
| `state.py` | the immutable `CSA2State` of one forward |
| `sequence.py` | document offsets and IDs of a packed row, and its re-layout for compression alignment (§3.6) |
| `sequence_parallel.py` | the window and the main K/V gathered over the GPUs of the SP group; the split of a row into the ranks' stretches is `ShardAlignedRow` in `sequence.py` (§3.13) |
| `attention.py` | `CSA2Attention`: layer modes, the shared K/V, the slot plan, the output projection |

### 3.3 `xtuner/v1/module/decoder_layer/deepseek_v41/`

`SinglePassHC` and `SinglePassHCConfig` live in `module/decoder_layer/residual_connector.py`
and `hc_coefficients` / `hc_collapse` there share `mhc.py::sinkhorn_normalize`.
In `deepseek_v41/`: `engram.py` (N-gram hashing, the table and row sharding, §3.11),
`router.py` (`DeepseekV41NoAuxRouter(Config)` and `DeepseekV41Gate`),
`weight_dequant.py` (released weight decoding), `engram_save.py` (streaming row export)
and `decoder_layer.py` (composed `DeepseekV41DecoderLayer`, built from `MoEFFN` with
`gate_override` and two `SinglePassHC` sites, not by subclassing `MoEDecoderLayer`).

### 3.4 `xtuner/v1/model/moe/deepseek_v41.py`

`DeepseekV41Config` reads the released `config.json` directly (the installed
`transformers` has no `deepseek_v41`), `DeepseekV41` builds the composed layers
and maps the checkpoint keys to and from the released names. It does not override
`_decoder_stack`, `_micro_batch_decoder_stack` or `_call_decoder_layer`: its
`_build_stack_hooks` returns `DeepseekV41StackHooks`.

`DeepseekV41StackHooks.before_stack` expands `[B, S, H]` embeddings (or
`inputs_embeds` given by `MoE._forward`) into `[B, S, hc_mult, H]` streams, builds
the compression-aligned row (`_row_state`) or this rank's stretch
(`_shard_row_state`) and computes Engram hash rows from `seq_ctx.input_ids` (which
`inputs_embeds` priority leaves intact). Constant row metadata and hash rows sit
in plain `__slots__` `_DeepseekV41StaticMeta` (never `@dataclass`); cross-layer
dynamic tensors (`pre_mix`, `compressed_kv`, `index_keys`, validity and selection
tensors) sit in tensor-only `_DeepseekV41Carry(NamedTuple)`. `layer_kwargs` rebuilds
`CSA2State` (with `position_ids` and `router_layout`) per layer so reentrant AC
keeps autograd edges on every carried tensor, and `after_stack` collapses with
`hc_collapse` and maps the result back to the caller's row or shard.
`router_layout` on `DeepseekV41DecoderLayer` maps `router_logits`,
`router_weights` and `router_topk_ids` back to caller token positions before the
layer returns, so `MoE`'s built-in aux-loss indexing and `return_router_results`
see caller-shaped tokens while streams stay on the stack layout.

### 3.5 Loading the released weights

`module/decoder_layer/deepseek_v41/weight_dequant.py::dequantize_released_weight` (re-exported
from `module/decoder_layer/deepseek_v41`) decodes one matrix of the
release: FP8 E4M3 with E8M0 scales over 32x32 blocks (the projections, the
shared experts, `engram.wkv`), FP4 E2M1 packed two per byte with one E8M0
scale per row and 32 columns (the routed experts), or FP8 with such row-wise
scales (`engram.embed`). It runs in row slices, and an E8M0 scale is a power
of two, so the result is exact.

`DeepseekV41` overrides two seams of the base loader for it:

- `_read_hf_tensor` decodes a weight whose companion `<weight>.scale` is in the
  checkpoint, and raises when a quantized weight has no scale. Without that
  check the quantized codes would be copied into the parameter as small
  numbers.
- `_prepare_head_load` lets strict loading accept the scale tensors and the
  tensors of the parts that are not built (vision tower, aligner, image
  tokens, draft module, image-token router bias).

Every rank reads the tensors of its own load plan, so a rank loads only its
own experts under EP.

### 3.6 Compression alignment of a packed row

The indexer addresses a main-KV position by physical position divided by the
compression ratio, so the first token of a document has to open a compression
group. A packed row of XTuner does not guarantee that, and the collator is left
alone: `DeepseekV41StackHooks.before_stack` re-lays the row out before the first
layer and `after_stack` maps the collapsed results back after the last one, as the
reference does.

`csa2/sequence.py::compression_aligned_row` inserts padding after a document
whose span would leave the next one off a boundary. The alignment is the least
common multiple of the compression ratios. The inserted padding belongs to no
document: it is never a key nor a query, Engram does not look across it, and
it carries no supervision. `aligned_row_maps` keeps the caller's row width
(padding included) as the minimum row width and completes the last compression
group, so the aligned row is never narrower than the caller's row.

The stack runs on the aligned row from the first layer to the last. After each
layer `router_layout` restores `router_logits`, `router_weights` and
`router_topk_ids` to caller token positions (zeroed at padding), so `MoE`'s
aux-loss indexing and `return_router_results` see caller-shaped tokens while
the residual streams stay on the aligned layout; `after_stack` collapses the
streams with `hc_collapse` and restores the hidden states to the caller's row
width. A row that is aligned already takes the old path.

### 3.7 Core changes

- `router/noaux_router.py`: `sqrtsoftplus` scoring.
- `model/base.py`, `module/attention/__init__.py`: `CSA2Config` joins the
  attention union.
- `model/__init__.py`: the config lookup of a checkpoint, by its `model_type`.
  There is no alias: the default configuration needs the tokenizer of the
  checkpoint for Engram and cannot build on its own.
- `ops/sparse_mla/cudnn_dsa.py`, `ops/sparse_mla/flash_mla_cudnn.py`: the
  attention sink on the kernel pair (§3.9).
- `ops/act_fn.py`: `native_clamped_swiglu_fp32`, the clamped SwiGLU computed in
  FP32 and rounded once, which alone takes the routing weight of every row into
  the activation; `get_gated_act_fn(act_in_fp32=)` for the unfused MLPs.
- `module/decoder_layer/moe_decoder_layer.py`: `router_weight_in_activation`
  hands the routing weights to the experts inside the activation; `MoEFFN.execute`
  is one entry point for single and micro-batch execution and a test can stand in
  for its routed branch to run the rest of the layer as production code; the
  layer refuses a routing weight in an activation that cannot take it.
- `module/dispatcher/__init__.py`, `base.py`, `torch_all2all.py`: the routing
  weight of every permuted row and the row of every (token, slot), both from
  `ops/moe/cuda/permute_unpermute.py::routing_weights_by_row`;
  `token_unpermute_sum_fp32` adds the experts' outputs of a token in FP32.
- `config/optim.py` (`MuonConfig`): the non-matrix declaration
  `get_muon_excluded_params` (§3.12), `moe_gate_up_joint`, and
  `split_fused_projections`; `optim/muon.py`: the AdamW step releases its
  intermediates early and Newton-Schulz keeps its buffers in place, both on
  the default path of every Muon run (§3.12); `swap_optimizer_bytes`, part of
  the state on the host.
- `model/base.py`: `BaseModel._fsdp_ignored_params`, the parameters a model
  shards itself (§3.11).
- `utils/loader.py`: `HFCheckpointLoader.load_rows` (§3.11).
- The chat template registration, see §3.8.

### 3.8 Chat template

Use `DeepseekV41VLTokenizeFnConfig(model_path=...)` for both pure-text and
multimodal rows (`OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1")`
has been removed and raises `ValidationError`, a `ValueError` subclass, so text
and VL SFT share a single entry point; multimodal corpora with images must also
set `DatasetConfig(class_name="VLMJsonlDataset", ...)` and
`collator="deepseek_v41_vl_sft_collator"`). Both modes read OpenAI
`{"messages": [...]}` objects and share the same renderer. A minimal reasoning
row is

```json
{"messages":[{"role":"user","content":"What is 12 + 8?"},{"role":"assistant","reasoning_content":"Adding 8 completes the second ten.","content":"20"}]}
```

The renderer infers thinking from an assistant's `reasoning_content`
(also accepted as `thinking`), a reasoning budget, or `thinking_mode="thinking"`.
**Thinking defaults to `reasoning_effort="max"` (100) in XTuner.** For the
release encoder's original default, pass `"high"` (75). `"low"` selects 50.
An integer from 1 to 100 selects the exact budget. A plain conversation
stays in chat mode. In JSONL, `"none"` explicitly selects chat and rejects
conflicting reasoning. Rebuild any manually named token caches when changing
the budget. Automatic cache keys include the renderer revision.

The effort prefix and opening `<think>` belong to the prompt. Supervision
covers the assistant's reasoning, closing `</think>`, answer, DSML calls and
EOS, subject to the message loss mask. `DeepseekV41VLTokenizeFnConfig` defaults
to `drop_thinking=False` so multi-turn SFT retains full reasoning chains (set
`drop_thinking=True` to strip earlier reasoning in conversations without tool
schemas, which remains the default on low-level `DeepseekV41ChatMessages`).

Pass `tools` with the sample or its system prompt. Put `tool_calls` on the
assistant and reply with one `role="tool"` message per `tool_call_id`, or
supply a list of `{"id": "...", "output": [...]}` results in one tool message.
Results follow call order, including any images. Schemas and results carry
no loss. If a length limit cuts a supervised structured response, the
tokenizer rolls back to a complete response. A row with no usable response
left gets length zero.

For image blocks, supply `image_url.url` and `image_url.image_wh` (width,
height). `min_pixels` is an upscaling target. `max_pixels` caps the padded
area and `max_image_tokens` caps a whole image span, including delimiters
and row separators. The cache and runtime use the same grid. With a fast
tokenizer, `literal_special_tokens=True` preserves control-token spellings
in data as ordinary text while the template still emits control IDs.

Per-item and per-token types use HF-native DeepSeek-V4.1 `token_types`
without any `+1`/`-1` shift: `TEXT = -1`, and `IMAGE_START`, `IMAGE`,
`IMAGE_NEW_LINE`, `IMAGE_END` are `0, 1, 2, 3`. `tokenize_with_images`,
`DeepseekV41VLTokenizeFunction` and `DeepseekV41VLDataItem` emit the key
`"token_types"` (never `"mm_token_type_ids"`).

The VL collator packs through Layer 1's `pack_vl_instances` with
`DeepseekV41VLPackAdapter`: the native `-1..3` types live in
`seq_ctx.extras["v41_image_markers"]` (`V41ImageMarkersExtra`, a plain
`__slots__` `ContextExtra` with `is_visual=True`), padded with `TEXT` (`-1`),
while `seq_ctx.mm_token_type_ids` derives shared `ModalityId` values (`0` for
`TEXT`, `1` for `markers != TEXT`) and stays on `ModalityId` semantics.
`_v41_item_markers` reads only `item["token_types"]` (never falling back to
`mm_token_type_ids`, so GLM's `0/1/2` ids are never misread as V4.1 types) and
requires exact shape `(1, len(input_ids))` — 1D `(L,)` or `(2, L)` are rejected.

`DeepseekV41VLPackAdapter.is_valid_item` filters before type lookup:
1. Pre-shift `placeholders == 0 and expected > 0` (without
   `_post_shift_truncated`) raises `ValueError` (wrong `image_token_id`).
2. `placeholders != expected` warns and returns `False`, dropping corrupt rows
   before inspecting `token_types` (missing types on a dirty row never crash).
3. Surviving visual items (`expected > 0`) missing `token_types` raise
   `ValueError`; any present `token_types` must have shape `(1, len(input_ids))`.
Pure-text items without `token_types` default to all `TEXT (-1)`, packed
markers must sum to `input_ids` length minus `num_padding` before padding by
`num_padding` with `TEXT` (never silently sliced), and truncation slices
`token_types` on shallow copies so reused oversized cache items are never
mutated. Spans cut by post-shift truncation and oversized items whose first
image falls past `pack_max_length - 1` are dropped; a pack with no valid item
falls back to a no-loss placeholder (`pixel_values=None`, all labels
`IGNORE_INDEX`, `token_types` filled with `TEXT`).

Across `SequenceContext.cat`, segments lacking `v41_image_markers` are filled
by `V41ImageMarkersExtra.fill_missing` with `TEXT (-1)` over their token length
(`input_ids.shape` or `inputs_embeds.shape[:-1]`); a segment carrying
`pixel_values` or `image_grid_thw` without the extra raises `ValueError`
instead. `TrainTeacherManager.construct_teacher_seq_ctx(..., is_composed=False)`
strips all `is_visual=True` extras (including `v41_image_markers`) for text-only
teachers without mutating the student, while VLM teachers keep them intact.
In RL, `MultimodalInfo["token_types"]` (numpy `(1, prompt_len)` prompt-only or
`(1, length)` full training row covering tool-result images) is converted to a
CPU `torch.long` tensor in `get_train_seq_ctx`: prompt-only rows are right-padded
with `TEXT (-1)`, other shapes raise `ValueError`, and the result is stored in
`extras["v41_image_markers"]` plus `mm_token_type_ids = (types != TEXT)` when
`mm_token_type_ids` was not explicitly supplied.

Under sequence parallelism, `V41ImageMarkersExtra.split_sp` pads with `TEXT`
(`-1`) up to `pad_len` and stores **`raw_markers=padded`** — the full padded row
matching `SequenceContext.raw_input_ids` and upstream `#2553`'s
`raw_token_types`. `unsharded_markers` reads `raw_markers` directly (moved by
`to()` and sent through `sp_batch_broadcast` with identity dedup) so vision SP
needs no `all_gather`.

To pack several widths, set `DataloaderConfig(pack_level="soft",
pack_to_max_length=True, pack_max_length=32768, pack_length_buckets=[16384,
32768], ...)`. Each sample enters the smallest fitting bucket. The sampler
forms a global batch of one width before sharding across DP. Rounding up
repeats rows within the same bucket. Resume with matching boundaries,
batch size and packing options. Finite samplers (`ParallelSampler`,
`LengthGroupedSampler`, `LengthBucketSampler`) save an exhausted epoch boundary
as `step == total_size` (legacy epoch-end `step=0` checkpoints restore as
exhausted without mutating the saved dict), while an explicit `set_epoch` start
at offset zero carries `at_epoch_start=True` so it is never confused with an
epoch end. Omit the buckets to keep a single width.

#### Plain chat in the original stage 2 comparison

The following records the initial text-only interface used in §5.3. The
structured SFT interface above extends that coverage.

`data_proto/messages/deepseek_v41_chat.py` renders the standard chat mode, the
layout the AutoModel recipes fine-tune with (`tulu3_chat_template.jinja`):

```
<｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>…
```

Every conversation starts with the BOS token and every message is rendered in
place, a system message in the middle of a conversation included. Only the
content of an assistant message and its `<｜end▁of▁sentence｜>` are supervised;
the prompt `<｜Assistant｜></think>` is not. An assistant message may carry
`loss: false`, and `only_last_assistant_loss` keeps the loss on the last answer.

The conversation is rendered into pieces separated by special tokens, and each
piece is encoded on its own. The tokenizer splits special tokens out before
anything else, so this equals the tokenization of the whole conversation; the
tests assert it on the released tokenizer. A tokenizer that lacks one of the
special tokens is rejected before any token is produced.

Thinking mode and tool calls have their own markup, which this template does
not render: they are rejected, also as fields of a message (`thinking`,
`reasoning_content`, `tool_calls`), rather than dropped silently. So are images
and every role but system, user and assistant.

Registered as `deepseek-v4.1` in three places: the messages module, its package
`__init__`, and `CHAT_TEMPLATE_MAP`.

### 3.9 Attention kernels and expert parallelism

The `flash_mla_cudnn` backend of `ops/sparse_mla` takes the sink
(`attn_sink`, FP32 `[heads]`): FlashMLA's sparse prefill returns the output
already weighing the sink, and a new cuDNN backward op returns `dq`, `dkv` and
`d_sink`. Without `attn_sink` that backend does what it did for GLM. The
`flash_mla_cudnn` backend of `csa2/sparse.py` hands it one packed row.

Three facts about these kernels matter for a model whose rows carry padding:

- **The cuDNN backward does not return on a query row without a single valid
  slot.** It hangs, at 100 % GPU, until the process is killed. The sink-aware
  backward runs the kernel on the rows that have one and leaves the others a
  zero gradient. The backward without a sink has no such guard: GLM never
  produces an empty row. Deterministic mode has no backward for a sink and
  raises.
- **FlashMLA reports +inf, not -inf, as the LSE of an empty row.** The public
  LSE is that of the sink-extended softmax, with the sink alone for such a
  row.
- **FlashMLA reads the slots in blocks of 128.** The slot count per query is
  the window and the selected main-KV positions, padded to a multiple of
  128. A row shorter than 1024 tokens selects fewer than 512 main-KV
  positions, and padding to 64, the first choice here, left the count at 320
  for 384 tokens: the kernel refused the row.

Under expert parallelism XTuner replicates every non-expert parameter on the
expert mesh (`MoE._replicate_other_params`) and keeps the activations plain.
`nn.Linear` rejects a plain activation with such a weight; the linear layer
XTuner builds for its own models materializes the weight first. Every
projection of this model uses that layer, and the Engram table lookup and gate
materialize their weights.

### 3.10 Configurations

`examples/v1/config/sft_deepseek_v41.py` fine-tunes the released checkpoint:
the configuration is read from it, the weights are decoded on loading, the chat
template is `deepseek-v4.1`. `SP_SIZE` splits every packed row over that
many GPUs (sequence parallelism, §3.13), `EP_SIZE` (eight by default) the routed experts, `FREEZE_ENGRAM_TABLES`
(default on) leaves the Engram tables out of training, `OPTIMIZER=muon` takes
`MuonConfig`, and `PROJECTION_BLOCK_SIZE` (0 by default, the release's arithmetic) fixes the row count
of the FP32 projections that decide routing and mixing. What is not validated
for this model is refused rather than run another way: compile and FP8 by the
model's configuration, `TORCH_COMPILE` by the example. It follows the
repository's other examples and saves DCP checkpoints unless `DEBUG_SKIP_SAVE` is set; it exports
in the Huggingface format only with a positive `HF_INTERVAL`; row-split Engram
tables export through streaming row writes (§3.11). The
release does not fit one node; the configuration was exercised on a crop of
its first four layers, `ci/config/deepseek_v41_flash_4layers.py` below.

For a reproducibility check, set the same environment on every rank before
launching both the uninterrupted run and the restart. All three switches
default to off. They control backward reductions during training and leave
the checkpoint format and loading policy unchanged.

```bash
export DCP_DETERMINISTIC_SINK=1
export DCP_DETERMINISTIC_ROWS=1
export DCP_LONG_KV=1
```

- `DCP_DETERMINISTIC_SINK` requests the native deterministic cuDNN backward
  for `flash_mla_cudnn` with an attention sink. Use a cuDNN frontend whose
  backward wrapper supports `deterministic`. Leave the separate global
  `XTUNER_DETERMINISTIC` flag unset for this backend. Each query must select
  distinct valid KV indices. The opt-in path checks this before dispatch
  because repeated keys can stall the SM90 relay. Repeated padding slots
  and sharing a key across queries are valid.
- `DCP_DETERMINISTIC_ROWS` groups repeated Engram row IDs on each owner
  with dense embedding backward. It applies to one-hop and two-hop sharded
  lookups and preserves the configured FP32 accumulation and world-size scaling.
- `DCP_LONG_KV` requires `DCP_DETERMINISTIC_SINK=1` and frontend support for
  `deterministic_relay_cluster_size`. At 524,288 or more KV rows, including
  compressed keys, it sets the relay width to 64 to reduce SM90 workspace.
  Shorter inputs use the frontend default.

These settings can increase step time. Check the restored state, packed
inputs and subsequent updates when comparing runs across machines.

`ci/config/deepseek_v41_flash.py` is a smoke test for one node. The released
model does not fit one, so it keeps the shapes that drive the kernels and the
memory of a layer (64 heads of width 512, the compression schedule, the frozen
32-head indexer with top-512, the expert intermediate size, one Engram table)
and shrinks the rest: six layers, eight routed experts, a small Engram
vocabulary, random weights, 4.8 billion parameters. `EP_SIZE` splits the
routed experts over the ranks, `SP_SIZE` splits every row over that many GPUs
(§3.13) and `SPARSE_ATTN_BACKEND` picks the attention backend. It saves
nothing and is not in the CI matrix yet.

`ci/config/deepseek_v41_flash_4layers.py` trains the released weights of the
first four layers on one node: the crop that
`xtuner/tools/model_converters/make_deepseek_v41_crop.py` writes (one Engram
table), eight-way expert parallelism, the table frozen, Muon with 26 GiB of
optimizer state per rank on the host, and every row of 8192 tokens split over
two GPUs. Over twenty updates on eight H200 the loss went from 14.12 to 11.55
at a peak of 120 GiB and 8.3 s an update at the median (2026-12-23). It saves
nothing.

Intra-layer (Domino) micro-batches run through `MoE._micro_batch_decoder_stack`
and `DeepseekV41StackHooks` (`intra_layer_micro_batch` defaults to 1 in the
example). `return_hidden_states` is not supported and raises in `build()`.

### 3.11 Engram tables split by rows

The release has two Engram tables of 384 million rows, 98 GB each as released
(FP8 with its scales; 197 GB in BF16). A whole copy on every rank leaves no
room for the model, so the tables are split by rows once the model is sharded (`engram.shard_rows`, on by default; off, a
table stays where the other parameters are).

- **Rows.** Rank `r` of `W` owns rows `[r * ceil(N / W), min((r + 1) * ceil(N / W), N))`,
  which is what `Shard(0)` and `torch.chunk` give it. The first table of the
  release divides by eight; the second does not, so its last rank owns six
  rows fewer. The split is the one the rest of XTuner assumes for a `Shard(0)`, so
  the checkpoint code of the base class cuts the table the same way. A table
  whose rows do not reach every rank is rejected.
- **Initialization.** `EngramTable.init_weights` fills the rows of the rank
  without gathering the table: the generic initializer would materialize the
  whole logical table first, 732 GiB on the largest released table. The rows
  come in blocks of 65,536, every block from a generator seeded with the seed
  of the run and the first row of the block, and a rank draws whole blocks and
  keeps its rows of them. A row is the same whichever rank holds it, as it is
  for a parameter the generic initializer fills.
- **Parameter.** The weight becomes a `Shard(0)` DTensor on a mesh of all the
  ranks, and FSDP leaves it alone through the new `BaseModel._fsdp_ignored_params`
  hook: it is not sharded again, not cast for the forward, and its gradient is
  not reduced by FSDP. A table that is trained keeps the master dtype and its
  rows are cast on the way out, as FSDP casts the parameters it manages. A
  table that is frozen is stored in the dtype of the forward.
- **Lookup.** `EngramTable.forward` goes through an autograd function. The
  forward sorts the row numbers by owner, exchanges the counts and the row
  numbers with two all-to-alls, gathers the rows it was asked for, and sends
  them back with a third. The backward sends the row gradients back the same
  way, adds them into the local rows and divides by the number of ranks: the
  mean over the ranks, which is the reduction FSDP gives its own shards.
- **Optional two-hop lookup.** Set `engram.lookup_inner_group_size = 8` on the text
  model for 32 hosts of eight GPUs with contiguous ranks per host. This builds
  a separate `(32, 8)` lookup mesh. A request for rank 83 from rank 0 travels
  via rank 3 within the host, then across hosts to rank 83. Each hop gathers
  counts in its subgroup and exchanges only requested IDs or rows. Replies
  retrace the path and gradients follow the requests, with one division by
  256. The weight mesh and checkpoint layout stay unchanged. This bounds
  lookup group sizes at the cost of extra sorting and a second exchange.
  The first hop groups contiguous ranks. Its size must divide the world size,
  with at least two groups of at least two ranks. Both SFT examples read only
  `V41_ENGRAM_LOOKUP_INNER_GROUP_SIZE` for this setting. Set it to `8` for this
  layout or leave it unset for direct lookup.
- **Loading.** A rank reads its rows only: `HFCheckpointLoader.load_rows`
  reads a range of rows of a safetensors tensor, and `DeepseekV41._load_hf_param`
  routes the tables there, with the rows of their scales. A released table is
  12 GB a rank on eight GPUs instead of 98 GB.
- **Gradient norm and optimizer.** The gradient is a shard on the mesh of the
  tables; `cal_grad_norm` groups by mesh and reduces it there, and the
  optimizer sees a parameter like the others.
- **Tables left out of training.** `freeze_engram_tables` on the model
  configuration marks the tables as not trained when the layers are built.
  The tables of the release have 384 million rows: on one node of eight H200
  their gradients and optimizer states do not fit next to the experts. A table
  that is not trained gets no FP32 master copy and is stored in the dtype of
  the forward; the rest of the Engram modules, `wkv` and the gate, is trained
  as usual. AutoModel has the same switch: `freeze_config.freeze_parameters`
  with `model.layers.1.engram.embed.weight`.

### 3.12 Muon

`OPTIMIZER=muon` in the example takes XTuner's `MuonConfig`. Every group is
clipped and the head takes `lr / sqrt(hidden_size)`, as the GLM-5.3-Flash
example sets it. The rest of its settings are AutoModel's Muon conventions,
which the alignment with AutoModel settled on: the fused projections are
orthogonalized whole (`split_fused_projections=False`), the embedding and the
head are not decayed, and each expert's gate and up projections form one
matrix (`moe_gate_up_joint`). Conventions like these move the 20-update loss
curves of two implementations apart by amounts that rounding-level arithmetic
differences do not, so they are part of what an alignment has to match.
`MuonConfig` routes by shape. Every trainable 2D parameter that is not the
embedding or the head goes to Muon, the fused expert weights with their expert
counts. Two things in this model do not fit a rule by shape:

- **Fused projections.** `wq_b` maps the query latent to all 64 heads, `wo_a`
  holds one matrix per group and Engram's `wkv` reads the same hash-head rows
  into a key per stream and one value. The modules declare their row blocks as
  GLM-5.2 does, with `get_muon_split_sizes`: one block per head (`head_dim`
  rows), per group, and per output of `wkv` (`hidden_size` rows).
  `MuonConfig` follows these declarations by default; the example turns them
  off with `split_fused_projections=False`, because AutoModel's Muon takes each
  projection as one matrix.
- **Parameters stored in 2D that are not a matrix.** The Engram table is a
  lookup like the embeddings, and `q_weight` and `k_weight` scale the streams
  channel by channel. A module declares them with `get_muon_excluded_params`,
  which `MuonConfig` honours by putting them in the AdamW group. Without it
  the table would take Muon with its learning rate scaled by
  `sqrt(rows / columns)`, about 400 times.

The Muon state is one momentum per parameter, against two moments for AdamW;
with `SWAP_OPTIMIZER=1` it stays in host memory, as AdamW's does, and
`swap_optimizer_bytes` keeps only as many bytes of it there per rank as given,
the largest parameters first. Two rewrites of the optimizer are on the default
path of every Muon run and have no switch: the AdamW step releases its
intermediates early and Newton-Schulz keeps its buffers in place. Both are
bitwise equal to what they replace; on this model's eight-GPU Muon run the
peak per rank dropped by 6 GiB. The step time was not compared before and
after, and neither was another model.

### 3.13 Sequence parallelism

With `sp_size` above one the trainer splits every packed row into contiguous
shards of equal length (padding the row to a multiple when needed), keeps the
document lengths in global coordinates and leaves the rest to the model. The
model keeps the split as it is and does not touch the trainer.

Under sequence parallelism the padding of the caller's row stays in the aligned
row (§3.6) as invalid tokens, so that a rank whose shard holds nothing else still
has a stretch to run on. Every rank derives the maps
of the whole aligned row from the document lengths; it keeps the tokens whose
caller position falls in its own shard, plus the padding inserted inside them.
The stretches differ in length by that padding, so the ranks agree on the
longest one with one all-gather (the padding counts are summed on the way) and
pad to it before a gather; a row index
compacts the gathered shards into the aligned row. The backward of a gather is
the reduce-scatter of the gradients, so a rank gets back what every rank's work
contributed to the tokens of its own stretch.

What crosses the tokens is handled in four places; everything else (mHC, the
router, the dispatch, the shared experts, the Engram lookup, the loss) is per
token and needs nothing.

- **Window K/V** is gathered over the ranks in every attention layer: one
  512-wide vector per token, 64 MiB for a row of 64K tokens.
- **The compressor** projects every token locally and pools the whole row on
  every rank, from the gathered projections, in the four layers that build a
  main KV; every rank then holds the same main KV and index keys.
- **The indexer** scores the queries of the rank's stretch against the keys of
  the whole documents, so its selection is the one a single rank would make.
  The slot plan takes the validity and the document IDs of the whole row for the
  window keys, and those of the stretch for the queries.
- **Engram** hashes the whole row on every rank, since a token's hash looks
  back at the three tokens before it, and each rank keeps the hash rows of its
  stretch.

The kernels are not changed: the sparse prefill takes the local queries and the
gathered K/V. The global batch size counts the rows the GPUs hold at once, the
world size over `sp_size`, and tensor parallelism is not supported.

The limits for the comparison against the whole row in FP32 on the CPU were
declared before the first run: logits within 1e-4 relative and 1e-5 absolute,
the loss within 1e-5, every gradient tensor within 1e-4 relative when its norm
is at least 1e-5 and within 1e-9 absolute below. Those in BF16 on eight GPUs
with FSDP, expert parallelism and every layer recomputed on both sides were
settled on measurement, in two revisions that §5.9 records: the loss within
1e-3, the gradient norm within 1e-2, the logits of the real tokens gathered
over the ranks within 1e-2 relative; a gradient tensor of norm 1e-3 or more
within 2e-2 of its norm with a cosine above 0.9999, a smaller one within 5e-5.
The results are in §5.9.

### 3.14 DSpark training

A **4+3** crop keeps four backbone layers and all three released DSpark
stages. The first stage reads three backbone features (`main_proj` expects
three), so the crop maps them to increasing zero-based layers (e.g. `1 2 3`).
This changes depth and feature selection while preserving released tensor
widths and quantization scales.

```bash
python xtuner/tools/model_converters/make_deepseek_v41_crop.py \
    --source "$RELEASE" --save "$CROP" --layers 4 --vision \
    --mtp-target-layers 1 2 3 --mode symlink
```

Keep the source mounted when using symlinks; `--mode copy` writes standalone
shards. Omit `--mtp-target-layers` for a backbone-only crop (stale `dspark_*`
metadata and `num_nextn_predict_layers` are cleared). The model config enables
the draft only via `from_hf(..., enable_mtp=True)` (`DeepseekV41BaseConfig.from_hf`
and `get_model_config_from_hf` both accept `enable_mtp`).

**DSpark stages on composed layers.** `dspark.py` subclasses Layer 4's
`DeepseekV41DecoderLayer` (no `MoEDecoderLayer` subclass, no `hc.py`): each
`DeepseekV41MTPStage` drives `self.attn_hc` / `self.ffn_hc` (`SinglePassHC`) and
`self.mlp.execute` (`MoEFFN` with `DeepseekV41Gate`) with SWA-only
`DeepseekV41DSparkAttention` over `[target_kv, draft_kv]` plus learned attention
sink. Stage 0 owns `main_proj`/`main_norm`, the last stage owns `norm`,
`markov_head` and `confidence_head` (FP32 `proj.weight` via `fp32_param_names`).
`get_muon_param_roles` marks the Markov lookup as embedding (AdamW) and the
confidence projection as matrix; `MoEBlock.num_routed_experts` lets `MuonConfig`
group the draft's `n_routed_experts` (128 in release) separately from the
backbone's.

**Stack capture without overriding `MoE._decoder_stack`.** Backbone feature
capture uses Layer 4's `capture_dspark_feature` / `detach_dspark_feature`
forward arguments (pre-attention stream mean after Engram, matching AutoModel's
`get_dspark_target_feature_modules`). `DeepseekV41StackHooks.layer_kwargs` passes
them per layer and `after_layer` restores `dspark_feature` from the aligned/SP
layout to the caller's row/shard layout (`plan.restore`); `-1` captures the input
stream mean before gathering. `after_stack` concatenates `target_layer_ids` in
order. Only `_forward` is overridden on `DeepseekV41` (and only when DSpark loss
runs or `freeze_backbone=True`); it reuses `MoE._decoder_stack` so aux-loss stats,
AC and offload stay on `MoE`. Target features are gathered across SP via
`gather_sp_sequence` (differentiable) and DSpark loss normalizes with the global
denominator (`DeepseekV41DSparkLossContext`).

**SFT.** The two tiny launchers default to training only the drafter, with
backbone, vision tower and projector frozen (`ENABLE_MTP=1`, `FREEZE_BACKBONE=1`).
The Python configs default to `ENABLE_MTP=0`; set `ENABLE_MTP=1 FREEZE_BACKBONE=0`
for joint training. `MTP_NUM_ANCHORS` caps anchors per row; `MTP_ANCHOR_MODE=dynamic`
seeds sampling from `MTP_ANCHOR_SEED` + `global_row_index` (trainer stamps
`global_row_index` per DP-interleaved row), and `fixed` replays the base seed.
`MTP_TOKENS_PER_ANCHOR` and `MTP_PRIORITIZE_SPANS` budget anchors by eligible
supervised positions and spans. DSpark anchors/targets exclude every position
marked non-text in `mm_token_type_ids` (all image-span positions on VL rows).
Because padding slots also carry `ModalityId.TEXT` (`0`), whenever
`seq_ctx.num_padding > 0` DSpark intersects `text_positions` with `doc_ids >= 0`
before masking `token_loss_mask` (`#2553` `af0f8829d`): dynamic anchor sampling,
explicit `anchor_positions` (`block_keep_mask & text_positions.gather(...)`) and
explicit `loss_mask` all exclude trailing padding as well as image spans. When
`mm_token_type_ids` is absent on a row, DSpark fails fast with `ValueError` if
`pixel_values` or `image_grid_thw` is present or `v41_image_markers` has any
marker `!= TEXT` (native `TEXT = -1`, never `0`), so native text/padding `-1`
markers never masquerade as image markers or trigger false failures.
Training exports (`save_hf` / `async_save_hf`) reconcile `config.json` from the
final merged weight map: `num_nextn_predict_layers` follows exported `mtp.<i>`
stages (must be contiguous from `mtp.0`), `dspark_*` fields drop when no draft is
exported, and `quantization_config` drops unless weights carry `.scale` or
`_scale_inv` companions. Engram tables split by rows stream row-shards straight
into per-table safetensors files on both save paths.

## 4. Deferred — decisions

- **A reference forward of more than the first layers.** With the released
  weights, layer 0 was compared with AutoModel in FP32 at the released widths
  and four layers on the CPU (§5.8). Layers 4 to 14 with the released weights,
  the Reindex layers and the second Engram table among them, have not been
  compared with a reference: their formulas are covered by the tiny FP32
  comparison.
- **Indexer kernel.** The tilelang top-k of `main` is not wired; the indexer
  runs in torch. A profile at the released shape (§5.6) puts its scoring at
  about 3 % of a training step, so it is not worth a kernel now.
- **BF16 against AutoModel** was done on the first four layers of the release
  on eight H200, rows of 8K, both sides with Muon under the same conventions:
  at the first update XTuner is +1.1e-4 from AutoModel in the loss and −8.1e-4
  in the gradient norm (both unsplit; +9.0e-5 and −1.2e-3 with the row split
  over two GPUs on both sides), and over updates 8 to 19 the mean relative
  loss difference is +1.4e-4. The gates were 1e-2 and 5e-2 at the first
  update; tighter limits are not declared, because the logits of a cropped
  model move under rounding-level noise (§5.8) and a difference of the
  kernels cannot be told from that noise at the logits. The numbers and the
  runs are in the alignment notes, not in this repository.
- **Saving a model with split tables.** Synchronous `save_hf` and `async_save_hf` both
  stream row-split tables through `save_engram_rows`: every rank writes its own rows into one
  single-key safetensors file per table, the table file is published after all ranks succeed,
  and `_write_hf_index` reconciles `config.json` and the merged `weight_map`. Each table needs
  only rank 0's index entry, and no rank gathers a whole table into memory.
- **The whole release on more than one node.** The release does not fit one
  node; the forty layers were never loaded anywhere. Fifteen layers load and
  run a forward on eight H200 (§5.8), without an optimizer step.
- **The README support tables** list the model as in progress: BF16 on one
  node is exercised on a reduced configuration and on a cropped forward of
  the release, not on the whole model. The model table of the docs lists it
  the same way.

## 5. Parity result against AutoModel (stage 1)

Reference: the `deepseek_v41` implementation of NVIDIA NeMo AutoModel, eager
attention. Both sides run the CPU in FP32 on a 6-layer, width-16 configuration
and exchange weights under the released key names, so the XTuner key mapping is
exercised too.

XTuner's MoE token permute has no CPU implementation and its Triton grouped GEMM
has no FP32 support. The XTuner model therefore runs its decoder layers under
`xtuner/_testing/deepseek_v41_torch_moe.py`, a plain-torch expert loop. The
whole-model comparison covers everything except the dispatch and grouped-GEMM
kernels, which are a BF16 GPU matter.

Limits declared before the first comparison: logits relative L2 ≤ 1e-4, cosine
≥ 1 − 1e-6, relative L2 of every gradient tensor ≤ 1e-4. The gradient limit was
revised once, after the two cases with Engram failed on it: a tensor passes when
the difference is at most 1e-4 of its norm plus 1e-9, the absolute limit of a
tensor without size. The rule was the larger of the two limits at first, which
jumped at a norm of 1e-5: a tensor of norm 1.1e-5 whose difference was rounding
(1.4e-9) failed on the relative side (2026-12-24, another draw of the
initialization); it passes on the sum, one percent above the relative limit
there. The reason is below the table. The
last three columns of the table are the worst tensor of the case: its relative L2,
its norm and its difference.

| Case | Logits rel. L2 | Cosine | Worst gradient | Norm | Difference | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| one sequence | 1.718e-07 | 0.999999940 | 4.303e-05 (`layers.3.hc_ffn_base`) | 8.7e-06 | 3.8e-10 | pass |
| one sequence, Engram on | 1.522e-07 | 1.000000000 | 1.993e-04 (`layers.5.hc_ffn_scale`) | 1.0e-06 | 2.0e-10 | pass |
| two packed documents | 1.230e-07 | 1.000000119 | 4.903e-05 (`layers.2.hc_ffn_scale`) | 6.5e-07 | 3.2e-11 | pass |
| right-padded sequence (real tokens) | 1.427e-07 | 1.000000000 | 1.901e-05 (`layers.1.hc_ffn_scale`) | 1.6e-06 | 3.1e-11 | pass |
| documents of 3 and 5 tokens, starts off compression boundaries | 1.750e-07 | 1.000000119 | 3.598e-05 (`layers.0.hc_ffn_base`) | 1.5e-05 | 5.5e-10 | pass |
| the same, plus 3 padding tokens | 1.563e-07 | 1.000000000 | 4.292e-05 (`layers.2.hc_ffn_base`) | 7.4e-06 | 3.2e-10 | pass |
| documents of 3 and 5 tokens, Engram on | 1.540e-07 | 0.999999881 | 1.358e-04 (`layers.3.hc_ffn_base`) | 2.2e-06 | 2.9e-10 | pass |
| documents of 1, 2 and 7 tokens, plus 2 padding tokens | 1.416e-07 | 1.000000119 | 2.104e-05 (`layers.5.hc_ffn_fn`) | 6.3e-04 | 1.3e-08 | pass |

Under the relative limit alone the two cases with Engram failed. A sweep of 12
seeds with Engram on and 4 without shows where the relative limit is exceeded.
With Engram on, 4 tensors in total, each among the three smallest of the 36 mHC
tensors by gradient norm (norm 2e-7 to 1.6e-6); their absolute differences (6e-11
to 2.3e-10) lie inside the range of the other mHC tensors. Without Engram it
happens as well (seed 1: 1.9e-4, seed 3: 1.1e-4). This is what FP32 rounding looks
like on a gradient that is a cancelling sum, but it is not a proof. The largest
absolute difference on an mHC tensor in the eight cases is 3.8e-10, on a tensor
of norm 8.7e-6 that passes the relative limit; the largest difference among the
worst tensors of the eight cases is 1.3e-8, on a tensor of norm 6.3e-4 whose
limit is 6.3e-8. The file gives 35 passed and 1 skipped, the 4-layer comparison
with the released weights, which needs `XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`.

### 5.1 Differences that are by design

- **Padding positions.** The reference keeps padding out of its expert routing;
  XTuner computes every physical token. The values left at padding positions
  are not compared. A loss on the real tokens only gives the same gradients.
- **The pad row of the token embedding.** XTuner builds the embedding with
  `pad_token_id` as its padding index, which freezes that row; the reference
  trains it. The two differ only where a pad token is part of the real text.
  The gradient comparison leaves that row out.
- **Top-k ties.** Indexer queries and keys are MXFP4-quantized, so different
  keys often score exactly equal, and which tied key the top-k keeps depends on
  the width of the score tensor. A right-padded row of XTuner corresponds to
  the *packed* mode of the reference (padding is an invalid tail of the last
  document). The reference's unpacked right-padded mode keeps the padded width
  as key columns and may break the same tie differently.

### 5.2 Weight formats (stage 2)

Checked on the CPU against the reference decoder:

- Decoding is bitwise equal to `dequantize_checkpoint_weight` of the reference
  on random matrices of the three formats, including partial blocks at the
  edges.
- On tensors of the released checkpoint it is bitwise equal as well: eleven
  matrices (attention projections, indexer query, shared expert, routed
  experts of layers 2 and 39, `engram.wkv`) and a slice of 4096 rows of the
  Engram table of layer 1. The test is opt-in: `XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`
  points at a checkpoint directory.
- A tiny checkpoint written in the released formats, next to tensors of the
  unbuilt parts, loads strictly into the XTuner model with every parameter
  bitwise equal to the reference decoding. With the same stored tensors loaded
  through the reference's own adapter, the two models agree on the logits
  (relative L2 1.104e-07, cosine 1.000000119).
- A quantized weight without its scale raises instead of loading.
- A checkpoint of plain tensors under the released names, the layout of a
  fine-tuned model, loads the same way.

`from_hf` and `save_hf` of the base class profile accelerator memory and
synchronize the accelerator, so the CPU tests patch those two calls for
loading. Saving is left to the GPU tests.

### 5.3 Chat template (stage 2)

With the released tokenizer, the template agrees with
`tulu3_chat_template.jinja` of the AutoModel recipes on four conversations, with
and without the generation prompt: the same token IDs, and the supervised
tokens are the ones of the template's `{% generation %}` blocks (14 tokens with
3 supervised for a system, a user and an assistant turn, for example). The test
needs a checkpoint directory and the reference checkout.

### 5.4 Compression alignment (stage 2)

Four rows whose documents start off a compression boundary, aligned by both
sides themselves, against the whole-model limits of §5:

| Row | Logits rel. L2 | Worst gradient | Verdict |
| --- | --- | --- | --- |
| documents 3 and 5 tokens long | 1.750e-07 | 3.598e-05 (`layers.0.hc_ffn_base`) | pass |
| the same, 3 padding tokens | 1.563e-07 | 4.292e-05 (`layers.2.hc_ffn_base`) | pass |
| documents 3 and 5 tokens long, Engram on | 1.540e-07 | 1.358e-04 (`layers.3.hc_ffn_base`) | pass (norm 2.2e-06, difference 2.9e-10) |
| documents 1, 2 and 7 tokens long, 2 padding tokens | 1.416e-07 | 2.104e-05 (`layers.5.hc_ffn_fn`) | pass |

The third row went over the relative limit alone; its tensor is of the same kind
as the ones of §5, a small-norm mHC gradient. In the XTuner model alone, every
document of a misaligned row gets the logits it has on its own, and the padding
of the row comes back as zeros.

### 5.5 Attention kernels and expert parallelism (stage 2, one H200 node)

Limits declared before the first comparison; the kernel pair keeps the
tolerances its existing tests use (`BF16_ATOL` 1e-2, `BF16_RTOL` 1.6e-2,
`DKV` 3e-1).

| Comparison | Result |
| --- | --- |
| kernel with a sink against an FP32 reference, 256 queries, 640 slots, 3 empty rows | output within the limits; dq 3.3e-3, dkv 1.6e-2, d_sink 2.4e-3 in relative L2 |
| kernel backend against the torch backend, window-only layer | projected output 3.8e-3; gradients 1.7e-3 to 1.5e-2 |
| kernel backend against the torch backend, compressed layer | projected output 3.7e-3; gradients 2.0e-3 to 2.2e-2 |
| sink of -inf against the path without a sink | output and dq bitwise equal; dkv 1.6e-5, the kernel's own run-to-run distance |
| existing and new tests of the kernel pair, stock and deterministic mode | 48 pass |

The smoke configuration through the training entry, random weights, nothing
saved:

| Run | Steps | Loss | Peak memory |
| --- | --- | --- | --- |
| one GPU, torch attention | 5 | 12.82, 14.78, 12.96, 11.31, 10.86 | 93 GB |
| eight GPUs, torch attention | 50 | 12.58 over the first five, 6.59 over the last five | 30 GB a rank |
| one GPU, kernel attention | 5 | 12.8235 at the first step, 3e-4 from the torch backend | 93 GB |
| eight GPUs, EP 8, kernel attention | 20 | 12.17 over the first five, 7.88 over the last five | 66 GB a rank |

The 48 kernel tests and the parity suites are unchanged by the linear-layer
change.

### 5.6 Where the time goes (released shape)

One row of 4096 tokens through the smoke model (six layers), production path,
BF16, no FSDP and no optimizer:

| Attention backend | Forward and backward | Peak memory |
| --- | --- | --- |
| torch | 0.59 s | 69.4 GB |
| kernels | 0.27 s | 41.8 GB |

With the kernels a step launches about 9,700 kernels. The projections take
about 60 ms and the MoE group GEMMs about 70 ms; the rest is spread over small
kernels (the FP32 mHC arithmetic, the cache quantize-dequantize, the gathers of
the sparse attention). The indexer's scoring is about 7 ms.

### 5.7 Engram tables split by rows (stage 2)

Limits declared before the first comparison:

- A split table gives the rows a whole table has, bitwise, and its gradient
  is the mean over the ranks of the whole-table gradients of every rank:
  relative tolerance 1e-5.
- Under FSDP on eight GPUs, the loss with split tables equals the loss with
  whole tables, bitwise, and the table gradient equals an FP32 formula — the
  upstream gradients of every rank added by row number, averaged over the
  ranks — to a relative tolerance of 1e-5.

| Check | Result |
| --- | --- |
| CPU, three processes over gloo: a 37-row table over 13, 13 and 11 rows, in FP32 and in BF16; a frozen table in BF16 | pass |
| CPU, the same three processes: a model with a 113-row table (38, 38, 37) against a model with the whole table | pass: loss bitwise equal, gradient within the limit |
| CPU, the same three processes: a released table loaded by rows | pass: each rank holds the decoded rows of its range, and the loader never reads the table whole |
| eight H200, FSDP, data parallel 8 | pass |
| eight H200, FSDP, expert parallel 8 | pass |

The gradient norm groups the table gradient on the mesh of the tables, and
SGD takes one step of it.

The smoke configuration through the training entry with the tables split,
against the runs of §5.5 with whole tables (the same seeds and data):

| Run | Step 1 loss | Last loss | Step 1 grad norm | Peak memory | Time |
| --- | --- | --- | --- | --- | --- |
| eight GPUs, torch attention, 50 steps | 12.83436394, the same | 6.59945679 against 6.62265396 (3.5e-3) | 8.38105583 against 8.38062286 (5e-5) | 29.8 GB a rank, the same | 90 s against 91 s |
| eight GPUs, EP 8, kernel attention, 20 steps | 12.83359623, the same | 7.79528713 against 7.79799557 (3.5e-4) | 8.38297653 against 8.38306618 (1.1e-5) | 55.8 GB on rank 0, against 65.7 to 66.3 GB on the logged ranks | 61 s against 77 s |

The first step is a forward at learning rate zero, so its loss is the same to
the last digit. The gradient differs in the fifth digit: a whole table adds the
gradients of the rows it was asked for more than once in BF16, a split table
adds them in FP32. The two runs then drift apart a little. A rank no longer
holds the whole table four times over (weights, gradient and the two optimizer
moments, 2.56 GB each), which is the 10 GB of the expert-parallel runs.

Refused: the export in the released format of a model with split tables,
synchronous or not. Not verified: expert TP, CPU offload and compile together
with split tables. Rows cannot be read from a
`.bin` checkpoint; the loader says so instead of reading it whole.

### 5.8 The released weights (stage 2, one H200 node)

The release does not fit one node. `test_deepseek_v41_released_weights.py`
takes the first fifteen layers with both Engram tables, the embedding, the
final norm and the head, out of a directory of symlinks whose index keeps the
keys of those layers, so that the load is strict. Nothing is trained: the
forward runs in BF16, the routed experts are stored in BF16 because the FP32
copy of a frozen parameter does not fit, and they are split by ID over the
eight ranks.

Limits declared before the first run: a strict load; the sampled tensors
equal to the released ones decoded again; the same forward twice bitwise
equal; in every layer the kernel backend of the attention against the torch
backend on the same inputs at 1e-2; the routed experts as dispatch, grouped
GEMM and combine produce them against a plain FP32 loop at 3e-2; the fused mHC
write-back against the eager formula at 1e-3.

| Check | Result |
| --- | --- |
| load | 377 tensors a rank, strictly, nothing missing or unloaded; 72 to 106 s warm, 89 s on the last run; cold from the shared disk 9 and 14.5 min, and once more than 25 min; 113 GB |
| sampled values | seven tensors by rows on every rank, experts 0, 191 and 383 of layer 2 in the fused layout, eight rows from the first to the last of the range of every rank for both tables: all equal |
| the same forward twice | bitwise equal, both backends |
| attention, kernel backend against torch, same inputs | projected output 2.7e-3 to 4.2e-3 a layer, raw 1.3e-3 to 1.5e-3 |
| routed experts against the plain loop | 5.9e-3 to 8.7e-3 a layer over the tokens, 5.1e-3 to 5.5e-3 on average |
| fused mHC write-back against eager | 2.0e-5 over 30 calls |
| layer 0 against AutoModel in FP32, one GPU | relative L2 of the logits 1.0e-6 on 170 tokens; every intermediate value within 6.3e-7 on 32 |
| four layers against AutoModel in FP32, CPU: routers and quantizers on the same input, and given the experts with the quantizers bypassed | routers and quantizers bitwise equal; logits at relative L2 7.1e-7 |

The four layers are the window-only layer, the Engram layer, the first Full
layer with its compressor, indexer and main KV, and the layer that reuses the
index keys: every kind of layer, with the released weights. The comparison
with AutoModel is opt-in: `XTUNER_TEST_AUTOMODEL_DIR` for layer 0 on a GPU,
and that and `XTUNER_TEST_DEEPSEEK_V41_CPU_REFERENCE` for the four layers,
which take half an hour and about 900 GB of memory.

**Two criteria of a first version of the test were withdrawn on measurements,
and the four layers are compared where a mistake shows (the table below).**

*The logits across lengths and backends.* The first version asked for cosine
≥ 0.999 between the logits of the first 170 tokens on their own and inside a
2048-token sequence, and between the two backends. The measurements: 0.970
and 0.973 for the prefix, 0.974 and 0.960 for the backends. The cause is not
a leak nor a kernel; it is the router of the release.

- A perturbation of the embedding output by a relative 1e-3, the level of BF16
  rounding, changes the six experts of 6 % of the tokens at layer 0, 25 % at
  layer 2 and 92 % at layer 14 (the list with its order; the set changes for
  fewer tokens); the logits follow at cosine 0.967. A
  perturbation ten times larger gives the same cosine: the logits differ by a
  component that any rounding-level noise decides. The indexer's selection
  did not move at all.
- With the expert sets held to those of the unperturbed forward, the cosine is
  0.9992: the routing is the amplifier.
- AutoModel does the same. On four layers in FP32 with the same perturbation,
  its logits move from its own unperturbed logits by cosine 0.999096 and
  relative L2 4.25e-2, the numbers of XTuner to the last digit, with the same
  number of tokens a layer whose six experts changed (5, 9, 37 and 39 by
  list, 2, 4, 12 and 12 by set); and under the perturbation the two
  implementations agree to 9e-5 at 128 threads and 1.1e-4 at 70.
- The eighth-best router scores of layer 0 lie within 0.05 of each other for
  many tokens, and the scoring function `sqrt(softplus)` compresses them
  further. Which experts rank fifth to eighth is decided by rounding.

So at the logits of a cropped model no number tells a wrong kernel from a
right one, and the test compares where a mistake shows: the same inputs, one
layer. For the alignment phase this is a fact to start from: on fifteen
cropped layers, a perturbation of the embedding the size of BF16 rounding
moves the logits by a relative L2 of 0.25, and AutoModel reports a logit
cosine of 0.9939 against the official implementation on the whole model.

*The end-to-end logits against AutoModel.* The first version of the four-layer
comparison asked for the limit of the tiny comparison on the logits of the
whole forward, relative L2 ≤ 1e-4. A standalone script with 128 threads passed
at 1.107e-5. The test takes the default count of threads of the process, 70 on
the eight-GPU node it ran on, and failed three times at 4.227e-4. The count of
threads sets the order of the reductions, and with the released weights the
order is felt:

| Forwards of the four layers in FP32 on the CPU | Relative L2 of the logits |
| --- | --- |
| XTuner against AutoModel, 70 threads | 4.227e-4 |
| the same, 128 threads | 1.107e-5 |
| the same, 1 thread | 3.320e-4 |
| XTuner with 1 thread against XTuner with 70 | 4.395e-4 |
| XTuner with 128 threads against XTuner with 70 | 4.356e-4 |
| AutoModel with 1 thread against AutoModel with 70 | 5.278e-4 |
| AutoModel with 128 threads against AutoModel with 70 | 6.045e-4 |
| XTuner against AutoModel, given the experts, quantizers bypassed on both sides | 7.118e-7 |

In every one of these the two implementations select the same experts for
every token, and an implementation keeps its experts when the count of threads
changes. The routers are not what moves. On the input AutoModel's router had,
the router of XTuner selects the same experts with the same weights, bitwise,
in all four layers; and on what the quantizers of the cache of AutoModel were
given, the quantizers of XTuner give the same values, bitwise, on the seven
calls of a forward: the FP8 of the window KV, the MXFP4 of the indexer and
the NVFP4 of the main KV, 1.1 million values. What moves is which values cross
an edge of the grid of a quantizer: a value that rounding moves across an edge
changes by a whole step. Layer by layer, with everything on, the streams of
the two implementations differ by 2.7e-7 after layer 0, 1.0e-6 after layer 1,
6.3e-5 after layer 2 and 4.1e-4 after layer 3; with the quantizers bypassed,
by 2.7e-7, 3.6e-7, 4.8e-7 and 5.4e-7. Not measured: which quantizer
contributes most, and how many values cross an edge in a forward.

So the end-to-end logits of the release are not reproducible at 1e-4 from one
order of reductions to the next, within one implementation. The test compares
the discrete parts on the same input and the rest with the decisions given,
at the limits of the tiny comparison:

| Check | Limit | Result |
| --- | --- | --- |
| routers of XTuner on the input AutoModel's had | the same experts; weights within 1e-4 | same experts, weights bitwise equal |
| quantizers of XTuner on what AutoModel's were given | bitwise | 7 calls, 1,098,880 values, none differ |
| four layers given the experts of AutoModel, quantizers bypassed on both sides | logits relative L2 ≤ 1e-4 | 7.118e-7, cosine 1.000000000 |
| the same under the perturbation | ≤ 1e-3 | 7.187e-7 |

The forwards with everything on are reported, with the distances of the
streams layer by layer, and repeated with 1 and 128 threads.

The NLL of the prompt under the cropped model is 16.4, above chance (11.77).
That is the cropped model, not an error: AutoModel gives 16.39 for one layer
and 16.05 for four, and XTuner the same.

### 5.9 Sequence parallelism (one H200 node)

Against the same row on one rank, with the limits of §3.13.

*In FP32 on the CPU* (two and four interpreters over gloo, rows of four
documents whose starts fall off compression boundaries and whose documents
straddle the cuts): logits of the real tokens 4.5e-8 apart at most, the loss
the same, every gradient tensor within 9.5e-6 relative and the small-norm ones
within 5.4e-11 absolute. The existing tests and the comparison with AutoModel
are unchanged.

*In BF16 on eight GPUs*, with FSDP, expert parallelism 8 and every layer
recomputed on both sides, `sp=2` and `sp=8` against the whole row:

| Limit | `sp=2` | `sp=8` |
|---|---|---|
| loss within 1e-3 | 0 and 0 | 1.1e-7 and 0 |
| gradient norm within 1e-2 | 2.9e-4 and 1.8e-4 | 6.6e-5 and 1.5e-4 |
| logits of the real tokens, gathered, within 1e-2 | 0 and 0 | 0 and 0 |
| tensors of norm 1e-3 and above: within 2e-2 relative, cosine above 0.9999 | worst 4.4e-3 (`layers.5.input_layernorm.weight`) | worst 1.2e-2 (`layers.2.hc_ffn_fn`, cosine 0.999925) |
| smaller tensors: within 5e-5 | largest difference 3.5e-6 | largest difference 3.1e-5 |

How the limits were settled. The first version asked 2e-2 and the cosine of
every tensor, the limits of the GLM-5.2 sequence-parallel test; that failed on
mHC coefficient tensors whose gradient norm is 1e-7 to 1e-3, where a
difference of 1e-7 reads as 4e-1. The second version kept an absolute bound of
5e-5 for them, but compared stretches that recomputed every layer with a whole
row that did not; the review asked for the recomputation to match and for the
bound to come from measurement. The measurement (twelve runs of the same
comparison without limits, under the switches that stood for the candidate
explanations): a second identical sequence-parallel run differs by exactly
nothing, so a bound derived from that noise would be 1e-8; the whole row
recomputes or not, the result is the same to the last bit; a fixed row count of
the FP32 projections that decide routing and mixing changes nothing on a
20-token row (the GEMM of one row does not depend on how many rows it is run
with); an FP32 reduce-scatter in the gather's backward changes nothing
material. Of 288 tensors under `sp=8`, none of norm 1e-3 or more is over 2e-2,
and seven smaller ones are: mHC coefficient tensors and an attention sink,
1.9e-6 to 3.1e-5 apart, all within the absolute bound. The small tensors are
3-token stretches against a 20-token row in BF16; the difference is in the
per-rank matrix products themselves, and no mechanism on offer removes it. The
limits are therefore the relative one with the cosine for tensors of norm 1e-3
and above (the first version's, stricter than the second one, which asked the
direction only from 2.5e-3), and the absolute 5e-5 for the smaller ones, which
hid nothing larger than itself. The same model with only the recomputation
toggled runs next to the comparison as a control and passes the same limits.

Writing the test found a bug in `SequenceContext.split`: it wrote the shard's
positions back into the context it split (and not the input ids), so a context
split twice gave a shard whose positions were split twice. A trainer splits a
context once; the test splits one twice to measure the noise. Fixed in the
same PR, with a check in the CPU test.

*The smoke configuration end to end* (random weights, expert parallelism 8,
kernel attention, 20 updates): with `SP_SIZE` 1, 2 and 8 the loss goes from
12.83 to 7.74, from 12.84 to 7.66 and from 12.82 to 7.83; `max_memory` 55.8,
53.8 and 52.2 GB. The seconds per update grow with `SP_SIZE` only because the
global batch of eight rows is split into one, two and eight sequential
micro-batches. The first run of it failed: the configuration asked for
`clamped_swiglu`, which does not take the routing weight the layers multiply
into the activation, and it now takes `clamped_swiglu_fp32` and the
configuration refuses the others.

*Not fitting:* the first four released layers with both Engram tables do not
run a 16K row on eight H200, with or without `sp=2`, nor a 64K row with `sp=8`,
whatever part of the optimizer state is kept on the host. Every run completes
its first backward and fails in the all-reduce of the replicated gradients,
where NCCL cannot allocate: the peak is 116 GiB and the reserved memory 93 to
130 GiB. The optimizer state is not allocated before the first update, so
swapping it does not change that moment. What holds the memory outside the
allocator's account was not located.

## 6. Tests

- `tests/ops/test_kv_cache_quant.py`
- `tests/module/attention/test_csa2_{rope,sparse,indexer,attention,sequence}.py`
- `tests/module/test_deepseek_v41_{hc,engram}.py`
- `tests/module/test_noaux_router_sqrtsoftplus.py`
- `tests/model/test_deepseek_v41_moe.py`: CPU tests under the torch expert
  loop (construction, forward and backward, padding, the state under activation
  checkpointing, checkpoint keys); GPU tests (`gpu` mark) for the production
  expert path and the save/reload round trip.
- `tests/ops/test_flash_mla_cudnn_sparse_mla.py`: the sink on the kernel pair,
  and `tests/module/attention/test_csa2_attention.py`: the kernel backend of
  the model against its torch backend.
- `tests/datasets/test_deepseek_v41_chat.py`: the chat template, including §5.3.
- `tests/model/test_deepseek_v41_reference_parity.py`: the comparison of §5;
  it skips when AutoModel is not importable (`XTUNER_TEST_AUTOMODEL_DIR`).
- `tests/model/test_deepseek_v41_load.py`, added: the strict loading of the released layouts on
  a tiny XTuner model stored the way the release stores its weights, without the reference.
- `tests/module/test_deepseek_v41_engram.py`, added: the row ranges of a split
  table against `torch.chunk` and the row counts of the two released tables.
- `tests/model/test_deepseek_v41_engram_rows.py`: the loader reading rows
  (CPU); three CPU interpreters over gloo, a split table and a model with
  split tables against whole ones and a released table loaded by rows (§5.7);
  eight GPUs (`gpu` mark), split tables under FSDP with data parallelism and
  with expert parallelism.
- `tests/module/attention/test_csa2_sparse.py`, added: the slot count is a
  multiple of 128 for rows of 100 to 2048 tokens.
- `tests/model/test_deepseek_v41_released_weights.py`, opt-in
  (`XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`): the released weights, fifteen layers
  on eight GPUs with the experts split by ID (§5.8); and against AutoModel in
  FP32, layer 0 on one GPU (`XTUNER_TEST_AUTOMODEL_DIR`) and four layers on
  the CPU (that and `XTUNER_TEST_DEEPSEEK_V41_CPU_REFERENCE`), the discrete
  parts on the same input and the rest given the same decisions (§5.8).
  `TestTheComparisonOnASmallModel` in the same file runs the machinery of
  that comparison on the tiny pair of the parity tests, in seconds.
- `tests/module/attention/test_csa2_sequence_parallel.py`, added: the
  stretches of a row partition it and carry the right tokens, and a gather
  returns the whole row and hands every rank the sum of the gradients of its
  tokens; two and three processes over gloo.
- `tests/model/test_deepseek_v41_sequence_parallel.py`, added (§3.13): under
  sequence parallelism the model gives the loss, the logits and the gradients
  of the whole row. Two and four CPU interpreters over gloo in FP32, and eight
  GPUs (`gpu` mark) in BF16 with FSDP, expert parallelism and activation
  recomputation.
- `tests/optim/test_muon_param_routing.py`: which parameter `MuonConfig`
  sends to Muon and which to AdamW; a module's `get_muon_excluded_params`
  sends the parameters it declares to AdamW; `split_fused_projections=False`
  leaves the blocks a module declares alone.
- `tests/model/test_deepseek_v41_moe.py`, the Muon declarations (§3.12): the
  declared blocks cover the rows of the fused projections exactly, the Engram
  table and its two gains take AdamW, and the experts keep their counts; with
  the example's settings the groups take AutoModel's conventions.

## 7. Pitfalls found while integrating

- **`CSA2State` must be a pytree node.** Activation checkpointing is reentrant
  and goes through a pytree bridge: only tensors the bridge can reach get their
  autograd connection back. A plain dataclass is an opaque leaf, and the main
  KV inside it lost its gradient under checkpointing: the later layers no
  longer reached the compressor of the Full layer.
- **Reentrant checkpointing and `torch.autograd.grad`.** Parameter gradients
  are accumulated with `backward()` inside the recompute, so
  `torch.autograd.grad(loss, parameters)` returns nothing for them.
- **The padding that aligns a row must not be a query.** It closes the span
  of the document before it. Letting the indexer count it widens the score
  tensor of that document, and top-k then breaks an exact tie differently: the
  first comparison of a misaligned row against the reference differed on one
  real token for that reason. The indexer takes the real tokens of a document
  as queries and stops its keys where the document does.
- **Selection ties.** See §5.1. A test that assumes padding never changes a
  real token fails on them; `test_padding_tokens_do_not_change_the_real_tokens`
  holds the selections equal instead.

- **Under expert parallelism a plain `nn.Linear` fails.** XTuner replicates
  the non-expert parameters on the expert mesh; its own linear layer
  materializes the weight, `nn.Linear` does not ("got mixed torch.Tensor and
  DTensor"). Nothing shows on one GPU or with FSDP alone, where the weight is
  plain during the forward. The regression test runs two CPU processes over
  gloo with every non-expert parameter replicated.
- **Do not fork a test process after other tests used torch.** The first
  version of that regression test forked the pytest process and hung in the
  full suite, having passed on its own. It now starts a fresh interpreter per
  rank.
- **A test that hands every row to the cuDNN backward hangs on an empty
  row.** Give the path without a sink rows that all have a valid slot.
- **The rows of an uneven shard.** `Shard(0)` splits as `torch.chunk` does:
  every rank takes `ceil(N / W)` rows and the last rank what is left. Ten rows
  over three ranks are 4, 4 and 2, not the 4, 3 and 3 of a first attempt here;
  a probe of `distribute_tensor` on the eight-GPU node settled it. `DTensor.from_local`
  refuses uneven shapes under `run_check=True`; give it the global shape and
  stride instead.
- **gloo has `all_to_all_single`.** The CPU test runs the lookup and the
  gradient path as the GPUs do, in three interpreters; only NCCL is left to
  the GPU test.
- **A second model in a process gets the mesh of the first.** `init_device_mesh`
  returns a new mesh for a name that is taken, and torch attaches the DTensors
  built on it to the first mesh of that name, over the same ranks. The model
  records the mesh its tables report, not the one it built.
- **Change the dtype of a parameter before it is sharded.** FSDP takes a copy
  of the shards. The expert weights cast to BF16 after `fully_shard` reached
  the expert GEMM as FP32, and the Triton kernel, which reads every dtype but
  BF16 as FP16, stopped on the mismatch.
- **The pre-commit hooks cover `xtuner/v1` and `autotest` only.** A new test
  file is not checked by them; run ruff on it by hand.
- **Row numbers in the hundreds of millions and `torch.linspace`.** Sampling
  eight rows of a range with `linspace` computes in FP32, where the spacing at
  1e8 is 8: on six of the eight ranks the rows lay past the end of the range.
  The samples are computed in integer arithmetic.
- **A rank that fails leaves the others in a collective of NCCL for ten
  minutes.** The traceback of the failed rank is printed only after the
  barrier of the `finally` clause returns, which it never did. The barriers of
  the test go over gloo with a timeout, and a failure prints its traceback at
  once.
- **The harness of torch stops a test at 300 s.** Loading the released
  weights takes longer; `DISTRIBUTED_TESTS_DEFAULT_TIMEOUT` raises it.
- **A forward is collective.** A forward inside `if rank == 0` left the other
  ranks waiting in the all-to-all of the Engram lookup until the timeout.
- **The logits of the cropped model cannot judge a forward.** The first test
  compared logits across lengths and backends and failed at cosine 0.97, and
  the first reading was a leak. The layer-by-layer record showed every
  position moving by the same amount from a rounding-level difference, and
  holding the routing fixed removed it (§5.8). A perturbation experiment with
  AutoModel showing the same numbers is what settled it.
- **A test class without the `gpu` mark is deselected by `-m gpu`**, without a
  word beyond "1 deselected".
- **AutoModel cast to BF16 loses the FP32 of its mHC coefficients.** After a
  round trip through BF16, its layer 0 differs from XTuner's by 4.8 % at the
  logits in FP32, where XTuner, which keeps the coefficients in FP32, agrees
  with it to 8e-7. A comparison with AutoModel in BF16 has to keep the
  coefficients FP32 on that side.
- **The count of threads of a CPU process is part of the result.** It sets the
  order of the reductions. On the released weights the end-to-end logits with
  the quantizers of the cache on differ by 4e-4 to 6e-4 between two counts of
  threads of one implementation (§5.8), so a logits limit at 1e-4 passes or
  fails with the machine. A test that needs one has to set it, or to compare
  where rounding does not reach a decision.
- **A multi-process test under `timeout` leaves its workers behind.** The
  timeout kills the parent only; the eight ranks went on holding 117 GB a
  GPU. The runs here start under a small watchdog script that kills the whole
  process group at the limit, and rank 0's crop directory under `/tmp` is
  removed by hand after such a stop.
- **A load of the release needs the CPUs to itself.** Eight ranks load and
  dequantize on the CPU, with 16 to 70 threads each. Started next to the CPU
  comparison of the four layers, both crept: 300 threads on 140 cores. From a
  cold shared disk the load took more than 25 minutes; with the files cached,
  89 s.
- **New instrumentation is tried on the tiny pair first.** A hook of the CPU
  comparison took `hidden_states` from the keyword arguments where the layer
  passes it by position. Found on the release after 31 minutes of loading,
  it would have been found in seconds by `TestTheComparisonOnASmallModel`,
  which exists for that reason.
- **"Tokens whose experts changed" is a count of sets.** The top-k of the
  router returns the six experts in the order of their scores. A perturbation
  that ranks the same six differently changes the list and not the set: on
  four layers the count by list is 5, 9, 37 and 39 tokens a layer, by set 2,
  4, 12 and 12. The counts of §5.8 are by list.

## 8. Commit plan (stacked)

The integration is four stacked PRs on `main`; each one is checked on its own
(pydantic check, its tests) before the next:

1. **Shared building blocks** (`pr_dsv41_01_shared`): the cache quantization,
   the weight dequantization, the FP32 clamped SwiGLU with the routing weight
   and the FP32 unpermute-sum; the attention sink on the `flash_mla_cudnn`
   backend; `sqrtsoftplus` scoring and the routing weight carried into the
   experts' activation, with the dispatchers inside `MoEFFN`; the Muon
   declarations (`get_muon_excluded_params`, `moe_gate_up_joint`,
   `split_fused_projections`); the review fixes and the formatting of the
   test files.
2. **Muon memory** (`pr_dsv41_02_muon_memory`): the AdamW step's intermediates
   released early and Newton-Schulz's buffers in place; `swap_optimizer_bytes`.
3. **The model** (`pr_dsv41_03_model`): the CSA² attention modules; the
   single-pass mHC and Engram; the text backbone; the parity tests against
   AutoModel and the released weights; the chat template; the SFT example, the
   smoke test and this note; the single-node example on the first four
   layers; then the review fixes: configuration validation, the strict-loading
   tests without the reference, the block size of the FP32 projections, the
   CPU stand-in on the production expert path, the docstrings.
4. **Sequence parallelism** (`pr_dsv41_04_sequence_parallel`): local queries
   with gathered K/V under `SP_SIZE`, the 8-GPU parity test.

## 9. Vision-language compose model (Layer 8 on 8A)

Layer 8 adds the VL compose model `DeepseekV41ForConditionalGeneration(BaseComposeModel)`
and its `DeepseekV41BaseConfig`, on top of Layer 1's compose primitives, Layer 6's
VL data/collator, Layer 7's vision tower/aligner and Layer 5's text backbone.

### 9.1 Spans and markers in the data

An image block renders one image span of `h * (w + 1) + 2` tokens, all carrying
`image_token_id` (129264 in the release), with span roles `[IMAGE_START]`, per-row
`[IMAGE] * w + [IMAGE_NEW_LINE]`, `[IMAGE_END]`. `h` and `w` are patch rows/cols
rounded up to `downsample_ratio` (3 in the release).

Layer 6 separates two type encodings (never conflate them):
- `mm_token_type_ids` uses shared `ModalityId` values: `0` (`TEXT`) on text and
  padding, `1` (`ModalityId.IMAGE`) on **every position inside an image span**
  (delimiters included). The backbone's `_image_mask` is `mm_token_type_ids > TEXT`,
  which matches AutoModel's `vision_token_types >= 0` and drives both the router
  `bias_vl` and Engram exclusion/n-gram breaking, and tells DSpark which positions
  are text.
- `extras["v41_image_markers"]` holds `V41ImageMarkersExtra` (plain `__slots__`,
  non-dataclass `ContextExtra`) in HF-native `-1..3` numbering (`TEXT=-1`,
  `IMAGE_START=0, IMAGE=1, IMAGE_NEW_LINE=2, IMAGE_END=3` — never `+1`-shifted,
  so text/padding `-1` never collides with `ModalityId.TEXT=0`).
  `SequenceContext.split` calls its `split_sp` automatically: `.markers` is the
  local SP shard (padded with `TEXT=-1`), while `.unsharded_markers`
  (`raw_markers` fallback `markers`) keeps the full SP-padded row's markers —
  no `raw_mm_token_type_ids` and no SP `all_gather` for markers.

`deepseek_v41_vl_sft_collator` builds on `pack_vl_instances` via
`DeepseekV41VLPackAdapter`, reads each item's native `-1..3` `token_types`,
concatenates `pixel_values` and `image_grid_thw` (leaving patches on CPU in
transport dtype), pads `v41_image_markers` with `TEXT=-1`, derives
`mm_token_type_ids` (`0` for text and padding, `1` for image spans), and checks
span token counts against patch grids after pack-level truncation.

### 9.2 Merge and forward on `BaseComposeModel`

`DeepseekV41ForConditionalGeneration` inherits `named_towers()` (`language_model`
-> `model-language`, `vision_tower` -> `model-vision`, `multi_modal_projector` ->
`model-projector`), `prefetch_chain()` (wires `embed_tokens -> vision_tower.blocks[0]`
and `vision_tower.blocks[-1] -> multi_modal_projector -> language_model ->
layers["0"]` dynamically) and `iter_weight_sync_towers()` from Layer 1.

`forward(seq_ctx, loss_ctx)`:
1. Embeds `seq_ctx.input_ids` with `language_model.embed_tokens`.
2. Calls `encode_aligned_images(vision_tower, multi_modal_projector, pixel_values,
   image_grid_thw, sp_mesh=vision_sp_mesh)` from Layer 7's `vision_utils.py`. That
   helper delegates whole-image LPT partitioning, local tower+aligner encoding,
   empty-rank dummy forward and differentiable variable-length gather/unpad to
   `ImageFrameSharder.run_sharded`, and links delimiter embeddings by `* 0.0`.
   When `vision_config.shard_images_over_sequence_parallel=False`, `vision_sp_mesh`
   is `None` so every rank encodes all images. Rows without images pass 0 image
   grids through the same entry so `dummy_fn` runs once per rank.
3. `_merge_images` reads `v41_image_markers` via `seq_ctx.get_extra`: global image
   token count from `extra.unsharded_markers` is checked against
   `images.features.shape[0]` (raises `ValueError` before backbone collectives if
   spans cannot be filled), and local `IMAGE` positions gather features via a
   `cumsum` index map over `unsharded_markers` and `seq_ctx.shard_start` (zero SP
   collectives, no `.item()` on local counts). Delimiters (`image_start`,
   `image_newline`, `image_end`) are written with `torch.where` on local markers,
   everything cast to `embedded.dtype`, and `_linked` adds all vision tensors as
   `* 0.0` so every vision/aligner parameter gets a gradient on every rank (zero on
   ranks whose shard reads none).
4. Calls `self.language_model(seq_ctx.copy(inputs_embeds=inputs_embeds), loss_ctx)`
   keeping `input_ids` next to `inputs_embeds`. `MoE._forward` clones `inputs_embeds`
   for the residual stream while Engram hashes `seq_ctx.input_ids`.

`DeepseekV41BaseConfig.build()` and `from_hf()` force
`text_config.router.vision_bias=True` (`DeepseekV41NoAuxRouterConfig`), which makes
`DeepseekV41` build `bias_vl` on backbone and DSpark routers and set
`_router_vision_bias=True` (so `image_mask` masks Engram and selects `bias_vl` in
`DeepseekV41NoAuxRouter`). From-scratch `init_weights` starts `bias_vl` at zero.
A text-only `DeepseekV41Config.from_hf` leaves `vision_bias=False` and tolerates
`bias_vl`, `vision.*`, `aligner.*` and `image_*` keys as unbuilt extras.

`save_hf` / `async_save_hf` / `from_hf` reuse `BaseComposeModel` tower loops;
`_write_hf_index` delegates to `language_model._write_hf_index` to align
`config.json` once against the merged `weight_map`, and `save_hf` re-runs
`_write_hf_index_and_config` after tower saves so tower config copies cannot leave
stale draft/quantization metadata behind.

### 9.3 Verification

- `tests/model/test_deepseek_v41_vision_language.py`: marker splicing, empty-rank /
  stretch zero-linking, router `bias_vl`, checkpoint strict load, `save_hf` and
  `async_save_hf` round-trip (FP32 `bias_vl` exact), AutoModel CPU FP32 logits/loss/grad
  parity (single, aligned and misaligned packed, Engram on/off), SP=2 Gloo loss/logit/grad
  parity with shared vs replicated images, 2-GPU FSDP+EP tests.
- `tests/model/test_deepseek_v41_mtp.py` and `test_deepseek_v41_mtp_vl.py`: DSpark
  config/keys/Muon/strict load, masks, anchor sampling, joint/frozen training, AC,
  SP=2 FSDP parity, AutoModel DSpark logits/loss/grad parity, GPU MoE/save and EP+Muon,
  VL DSpark training and launcher contracts. `test_collated_image_row` covers native
  `-1..3` `token_types` through `deepseek_v41_vl_sft_collator` (`num_padding=2`) into
  `mm_token_type_ids` + `v41_image_markers` and checks both image-span and padding
  exclusion on dynamic and explicit draft anchors/targets.
- `tests/model/test_deepseek_v41_conformance.py`: `ModelConformanceSuite` gates on a
  tiny synthetic VL compose (HF byte-equal round-trip, RL `WeightIterator` bucket
  parity, micro-batch/AC/FSDP2 hygiene, 2-GPU SP parity) plus the 8A external Gold
  gates `M2` (`test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd`, `XTUNER_HF_IMPL=true`
  + `reference_numerics=True` VLM Twin full-vocab logits, text CE loss and
  `dL/d(pixel_values)` parity on CUDA) and `M3`
  (`test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf`, 2-GPU FSDP2 production
  path on two distinct image rows checking token-weighted `loss`, supervised `logits`
  and six key gradients — vision `wqkv`, aligner `w1`, CSA2 `wkv`, mHC `attn_hc.base`,
  MoE `fused_w1w3`, `lm_head` — against the AutoModel VLM Twin).
