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
which does not fit one node. See §4 for the remaining work.

## 1. What the model is

Sections 1 to 8 cover the text backbone and its optional parallel DSpark
drafter (§3.14). Section 9 covers the vision tower and aligner.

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
| Cross-layer state | `MoE._decoder_stack` / `_call_decoder_layer(previous_layer_results=)` | `csa2_state` goes into every layer as a keyword argument and comes back in the layer output |
| Custom layer | `MoEDecoderLayer._pre_moe_forward` / `_post_moe_forward` / `_build_output` | only these three are overridden; routing, dispatch and the expert merge are inherited |
| mHC write-back | `module/decoder_layer/mhc.py::hc_post` | reused for both sites |
| mHC coefficients | `mhc.py::hc_split_sinkhorn` | **not** reused: V4.1 is single-pass and follows a different operation order; `deepseek_v41/hc.py` follows the reference implementation |
| Router | `module/router/noaux_router.py` | `router_bias_update_speed=0` keeps `e_score_correction_bias` frozen; `"sqrtsoftplus"` was added to the scoring functions |
| FP32 under FSDP | `fp32_param_names` | pins the six mHC tensors, the sink and the compressor weights |
| Activation checkpointing | `model/utils/checkpointing.py` | used as is; `CSA2State` is registered as a pytree node (§7) |
| No checkpoint writing | `TrainerConfig(debug_skip_save=True)` | the smoke test and the single-node example; the SFT example saves like the repository's other examples unless `DEBUG_SKIP_SAVE` is set (§3.10) |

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
| `sequence_parallel.py` | the split of a packed row over the GPUs of the SP group: local queries, the window and the main K/V gathered (§3.13) |
| `attention.py` | `CSA2Attention`: layer modes, the shared K/V, the slot plan, the output projection |

### 3.3 `xtuner/v1/module/decoder_layer/deepseek_v41/`

`hc.py` (single-pass mHC coefficients and the collapse),
`engram.py` (N-gram hashing, the table, the gate, and the split of a table by
rows, §3.11), `decoder_layer.py`
(`DeepseekV41DecoderLayer`).

### 3.4 `xtuner/v1/model/moe/deepseek_v41.py`

`DeepseekV41Config` reads the released `config.json` directly (the installed
`transformers` has no `deepseek_v41`), `DeepseekV41` builds the stack and maps
the checkpoint keys to and from the released names.

### 3.5 Loading the released weights

`ops/weight_dequant.py::dequantize_released_weight` decodes one matrix of the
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
  tokens and unbuilt draft stages). Image-token router biases are required
  for the built stages when `vision_enabled` is on.

Every rank reads the tensors of its own load plan, so a rank loads only its
own experts under EP.

### 3.6 Compression alignment of a packed row

The indexer addresses a main-KV position by physical position divided by the
compression ratio, so the first token of a document has to open a compression
group. A packed row of XTuner does not guarantee that, and the collator is left
alone: `DeepseekV41._decoder_stack` re-lays the row out before the first layer
and maps the results back after the last one, as the reference does.

`csa2/sequence.py::compression_aligned_row` inserts padding after a document
whose span would leave the next one off a boundary. The alignment is the least
common multiple of the compression ratios. The inserted padding belongs to no
document: it is never a key nor a query, Engram does not look across it, and
it carries no supervision. The padding at the tail of the caller's row is left
out of the aligned row.

The stack runs on the aligned row from the first layer to the last. Only the
final hidden states and the kept router outputs go back to the caller's order,
and the token indices of the auxiliary-loss selection are mapped the other
way, so no layer pays for the mapping. A row that is aligned already takes the
old path.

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
  hands the routing weights to the experts instead of applying them when the
  outputs are combined; the dispatch, the experts and the combine are one
  method, `_routed_experts`, so that a test can stand in for them and run the
  rest of the layer as production code; the layer refuses a routing weight in
  an activation that cannot take it.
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

Both text and image SFT accept the following optional JSONL fields on each sample.

| Field | Meaning |
| --- | --- |
| `thinking_mode` | `"chat"` or `"thinking"`. If absent, a nonempty assistant `reasoning_content` (alias `thinking`) or an explicit effort enables thinking. |
| `reasoning_effort` | Integer 1–100 or `"low"` (50), `"high"` (75, default), `"max"` (100). The prefix appears once in thinking mode. |
| `drop_thinking` | Defaults to true. As in the released encoder, history before the last user or mid-conversation system message loses its reasoning. Tool schemas keep history. Use false to train every reasoning turn. |
| `tools` | OpenAI function definitions. These go on the first system message, inserting one if needed. Definitions can also be supplied directly on a system message. |

For example, one training row (shown formatted for readability) can contain
a complete tool exchange.

```json
{
  "thinking_mode": "thinking",
  "reasoning_effort": 50,
  "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}}],
  "messages": [
    {"role": "user", "content": "Look up record 7."},
    {"role": "assistant", "reasoning_content": "Use the record ID.", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "lookup", "arguments": {"id": 7}}}]},
    {"role": "tool", "tool_call_id": "c", "content": "Blue"},
    {"role": "assistant", "reasoning_content": "The lookup succeeded.", "content": "Blue"}
  ]
}
```

The assistant header including the opening `<think>` is masked. The generated
reasoning, closing `</think>`, answer, DSML calls and EOS are supervised together.
In chat mode the header includes `</think>`, which is masked. A per-message
`loss: false` or `only_last_assistant_loss` applies to the entire assistant turn.
Tool results can contain text or, for VL, a list of text and image blocks.
They are rendered inside user messages and masked. Parallel results are matched
by call ID and placed in the assistant's call order. The image grids, pixels
and placeholder spans follow the same order, even if replies arrive out of order.
The text and VL tokenizer hashes include the format revision. Rebuild explicitly
pinned caches when switching formats.

Parallel calls need unique, nonempty string IDs within the turn. Results must
cover all calls in that turn. One missing result ID is allowed if exactly one
call remains after matching the named results. A single unnamed call may use
a generated result ID. An assistant call can end a training example before
any results arrive.

For overlong thinking or tool-use examples, `SAMPLE_MAX_LENGTH` keeps the
prefix through the last complete supervised assistant turn that fits. This
includes EOS unless `wo_eos` is set. If no such turn fits, the tokenizer
reports zero tokens so the dataset drops the example. The turn loss masks
are applied before choosing the cutoff. Plain chat keeps its token limit.
The VL tokenizer drops any images and grids beyond the retained prefix.

Registered as `deepseek-v4.1` in four places: the messages module, its package
`__init__`, `CHAT_TEMPLATE_MAP`, and the dispatch of
`datasets/sft_tokenize_fn/openai.py`.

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
repository's other examples and saves unless `DEBUG_SKIP_SAVE` is set. The
release does not fit one node; the configuration was exercised on a crop of
its first four layers, `ci/config/deepseek_v41_flash_4layers.py` below.

To resume SFT, point `RESUME_FROM` at the directory containing `weights/`,
`train_state.json`, `lr_scheduler` and `dataloader`. Alternatively, set
`AUTO_RESUME=1` and reuse `WORK_DIR` to pick its latest training checkpoint.
Use just one of these options. Keep `DEEPSEEK_V41_MODEL_PATH` pointing to
the same HF source because DCP skips frozen parameters by default. Keep the
input data, packing, optimizer and total step schedule consistent. A standalone
HF export starts a new optimizer and data iterator.

`SNAPSHOT_INTERVAL` requests a rolling training checkpoint. Set
`CHECKPOINT_INTERVAL` as well to retain regular checkpoints. With saving
enabled the trainer also exports HF weights on the last step, so budget disk
space for both formats. `DEBUG_SKIP_SAVE=1` disables all writes of checkpoints
and HF weights while allowing a checkpoint to be loaded.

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
two GPUs. Over twenty updates on eight H200 the loss went from 14.12 to 11.56
at a peak of 120 GiB and 11.5 s an update at the median (2026-12-02). It saves
nothing.

Not planned: intra-layer micro-batches and `return_hidden_states` (both
raise).

### 3.11 Engram tables split by rows

The release has two Engram tables of 384 million rows, 98 GB each as released
(FP8 with its scales; 197 GB in BF16). A whole copy on every rank leaves no
room for the model, so the tables are split by rows once the model is sharded (`engram.shard_rows`, on by default; off, a
table stays where the other parameters are).

- **Rows.** Rank `r` of `W` owns rows `[r * ceil(N / W), min((r + 1) * ceil(N / W), N))`,
  which is what `Shard(0)` and `torch.chunk` give it. The first released table
  divides evenly by eight. The last rank owns six fewer rows of the second
  table. The split is the one the rest of XTuner assumes for a `Shard(0)`, so
  the initialization and the checkpoint code of the base class cut the table
  the same way. A table whose rows do not reach every rank is rejected.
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
- **Loading.** A rank reads its rows only: `HFCheckpointLoader.load_rows`
  reads a range of rows of a safetensors tensor, and `DeepseekV41._load_hf_param`
  routes the tables there, with the rows of their scales. A released table is
  12 GB a rank on eight GPUs instead of 98 GB.
- **Saving.** Both `save_hf` and `async_save_hf` stream each split table
  to its own safetensors file on a shared POSIX filesystem. Rank zero writes
  the header, then all ranks write their own offsets in bounded chunks.
  The largest chunk holds 32 MiB of checkpoint data or `hf_save_cfg.bucket_size`,
  whichever is smaller, with a minimum of one row. Only after every rank
  succeeds does rank zero rename the file and include its original key in
  `model.safetensors.index.json`. A failed writer reports its rank to all
  peers. Readers can load a different partition or load the whole table.
  Async export writes the table during staging, before training resumes.
  The background writer handles the remaining weights. The release stores
  these tables in FP8 with scales. An HF export stores their decoded BF16
  values, about 183.1 GiB of disk per table, including when they are frozen.
  The exported `config.json` follows the final weight index. Decoded weights
  without paired scales lose the source FP8/FP4 `quantization_config`. The
  number of prediction layers reflects the saved `mtp.*` stages. A backbone
  export clears the source DSpark settings. The source files stay unchanged.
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
row (§3.6) as invalid tokens of its last document, so that a rank whose shard
holds nothing else still has a stretch to run on. Every rank derives the maps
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

### 3.14 Native DSpark parallel drafter (`mtp.0` .. `mtp.2`)

`module/decoder_layer/deepseek_v41/dspark.py` implements the released three-stage
parallel drafter (`DeepseekV41MTPConfig` / `DeepseekV41MTPStage`), enabled via
`DeepseekV41Config(dspark=...)` or `DeepseekV41Config.from_hf(..., enable_mtp=True)`:

- **Target feature capture.** Each configured `target_layer_ids` block (default
  `[37, 38, 39]`, with `-1` selecting the embedding output) records the
  4-stream residual mean immediately after optional Engram and before `attn_hc`
  collapse, restored from the compression-aligned row back to caller positions.
  `mtp.0` projects the concatenated features with `main_proj` + `main_norm`.
- **Stage architecture.** Each stage subclasses `DeepseekV41DecoderLayer` with
  cache-free SWA-128 MLA (`DeepseekV41DSparkAttention`) over concatenated
  `[target_kv, draft_kv]` (FP8 block-32 STE quantization + FP32 `attn_sink`),
  single-pass 4-stream mHC, 1 shared expert, and `dspark_n_routed_experts=128`
  top-3 routed experts. `mtp.2` adds `norm`, rank-256 `markov_head`
  (`embed` + `head`, excluded from Muon), and FP32 `confidence_head.proj`.
- **Training objective & parallelism.** `DeepseekV41DSparkLossConfig` samples
  document-local packed anchors on the unsplit row (synchronized across `sp_mesh`
  when `SP_SIZE > 1`), gathers target features across `sp_mesh`, and computes
  cross-entropy + chunked FP32 probability L1 distance + BCE confidence loss
  calibrated across microbatches and ranks. `MuonConfig` groups MoE expert
  weights by the expert count of each module (384 for the target, 128 for the drafter).

Both SFT examples opt in with `ENABLE_MTP=1`. The source needs the native
draft weights and the target layers named in `dspark_target_layer_ids`.
`MTP_NUM_ANCHORS` selects a positive number of anchors per row (default 16).
With `FREEZE_BACKBONE=1` the examples train the drafter alone. The VL example
freezes both the tower and the aligner in that mode. When using the Python API
to freeze only the text target, gradients from its language loss still reach
trainable image features.

The VL entry uses `DeepseekV41BaseConfig.from_hf(path, enable_mtp=True)`.
The target sees the image embeddings before it captures features. Image
patches and span delimiters are excluded from draft anchors and targets,
even with dense labels. The draft stages process text tokens. On the VL path
each stage also keeps its released `mtp.*.ffn.gate.bias_vl` buffer in FP32
through strict HF loading and export. Disabling the drafter accepts
`mtp.*` in the input checkpoint and leaves it out of the export.

A four-layer [training crop](../../../examples/v1/config/README.md#native-dspark-draft-training)
can retain the three draft stages with `--mtp-target-layers 1 2 3`. The number of features
must match the input projection. The tool appends the original uncompressed draft schedule
to the shortened target schedule and drops references to removed KV, index and Engram layers.
The default crop omits the drafter and clears the associated metadata.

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
- **Full GPU checkpoint round trip.** Small split-table HF exports and a
  training-state round trip are covered on CPUs (§5.7). Exporting and
  resuming an entire released model on GPUs remain unverified.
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
the difference is at most 1e-4 of the larger of its norm and 1e-5, so a tensor of
norm below 1e-5 has an absolute limit of 1e-9. The reason is below the table. The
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

The CPU tests bypass accelerator profiling, synchronization and cache
clearing for `from_hf` and `save_hf`. The checkpoint readers and writers run
unchanged.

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
| CPU, three processes over Gloo, text and VL, synchronous and asynchronous HF | pass, the table bypasses full-tensor gathering and the saved BF16 values reload bitwise |
| CPU, a failed write on rank 1 | pass, all ranks see the error and the previous table remains intact |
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

The three-process CPU test with FSDP and AdamW also restores the
trainable table and its optimizer state through DCP. Applying the same next
gradient reproduced the next update bitwise. The default DCP policy skips
frozen parameters, so restore those from the original weights. For a
repeatable comparison use `SPARSE_ATTN_BACKEND=torch` with
`XTUNER_DETERMINISTIC=true`. The fast backend has no deterministic backward
for the attention sink (§3.9).

Expert TP, CPU offload and compile together with split tables remain
unverified. Reading rows requires safetensors. The loader rejects `.bin`
checkpoints for this operation.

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

### 5.10 Native DSpark checks

The small FP32 model compares single and packed rows with the AutoModel
target and drafter. It checks draft logits, confidence scores, each loss
term and draft gradients. The CPU sequence-parallel check compares the
loss and gradients over two Gloo ranks with an unsharded run.

With `XTUNER_TEST_AUTOMODEL_DIR` and `XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`
set, the checkpoint test reads six released FP8 and FP4 weights and
compares their decoded values bitwise against AutoModel. The VL tests
use a small local checkpoint with all three draft stages and two images.
These checks cover training and checkpoint I/O. They do not measure
end-to-end speculative decoding speed.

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
- `tests/datasets/test_deepseek_v41_tools.py` covers reasoning, tool schemas,
  DSML, supervision and image replies. Set `XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`
  to a release with `encoding/encoding.py` to compare prompts and tokens, then
  parse the supervised tokens with the released completion parser.
- `tests/model/test_deepseek_v41_reference_parity.py`: the comparison of §5;
  it skips when AutoModel is not importable (`XTUNER_TEST_AUTOMODEL_DIR`).
- `tests/model/test_deepseek_v41_load.py`, added: the strict loading of the released layouts on
  a tiny XTuner model stored the way the release stores its weights, without the reference.
- `tests/module/test_deepseek_v41_engram.py`, added: the row ranges of a split
  table against `torch.chunk` and the row counts of the two released tables.
- `tests/model/test_deepseek_v41_engram_rows.py`: the loader reading rows
  (CPU); three CPU interpreters over gloo, a split table and a model with
  split tables against whole ones, loading by rows, synchronous and asynchronous
  HF export, failed writes and FSDP checkpoint recovery (§5.7);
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
- `tests/datasets/test_deepseek_v41_chat.py`, `test_deepseek_v41_image.py`,
  `test_deepseek_v41_vl_tokenize_fn.py`, `test_deepseek_v41_vl_collator.py`:
  the vision-language data (§9.1, §9.6).
- `tests/model/test_deepseek_v41_vision.py`: the vision tower and the aligner
  (§9.2, §9.6).
- `tests/model/test_deepseek_v41_vision_language.py`: images in the backbone
  (§9.3, §9.4, §9.6).
- `tests/optim/test_muon_param_routing.py`: which parameter `MuonConfig`
  sends to Muon and which to AdamW; a module's `get_muon_excluded_params`
  sends the parameters it declares to AdamW; `split_fused_projections=False`
  leaves the blocks a module declares alone.
- `tests/model/test_deepseek_v41_moe.py`, the Muon declarations (§3.12): the
  declared blocks cover the rows of the fused projections exactly, the Engram
  table and its two gains take AdamW, and the experts keep their counts; with
  the example's settings the groups take AutoModel's conventions.
- `tests/model/test_deepseek_v41_mtp.py` (§3.14, §5.10) checks quantized and
  plain strict checkpoint round-trips, SWA-128 causal and packed cross-document
  isolation, stop-gradient boundaries (`detach_target_features`,
  `detach_embed_and_head`, `freeze_backbone`), activation checkpointing, CPU
  `FSDP2 + SP=2`, AutoModel single and packed FP32 parity, released safetensors
  dequantization, single-GPU BF16 production MoE + save/reload, and 2-GPU NCCL
  `FSDP2 + EP=2 + Muon`.
- `tests/model/test_deepseek_v41_mtp_vl.py` checks image-conditioned training,
  text-only anchor selection, freezing, the VL entry point and an HF export
  that reloads strictly with or without the draft stages.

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
   experts' activation, with the dispatchers and `_routed_experts`; the Muon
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

The vision side continues the stack on top of the fourth, in five more layers
(§9): 5. the data, 6. the vision tower and the aligner, 7. images in the
backbone, 8. the documentation and the examples, 9. the images of a row
shared over the sequence-parallel ranks.

## 9. Vision: images in the backbone

Sections 1 to 8 are the text backbone alone. This section is what came after,
in four more layers of the stack: the data (5), the vision tower and the
aligner (6), the model that reads images (7), and the documentation and the
examples (8). Status (2026-12-13): checked on the CPU, in FP32, on small
configurations, against the released `inference` code and against AutoModel,
and on one node of eight H200: on the small configurations, and on the
released weights of the first four layers with their vision side, over twenty
updates (§9.5). What is left is in §9.7.

### 9.1 What an image is, in the data

The chat layout of §3.8 renders an image block in a user message or a tool result as one image
span, every position of which carries the image token (`image_token_id`, 129264
in the release):

```
[IMAGE_START] ([IMAGE] * w + [IMAGE_NEW_LINE]) * h [IMAGE_END]
```

`h` and `w` are the token rows and columns of the image: its patch grid, each
edge rounded up to the merge ratio of the aligner (3). The image takes
`h * (w + 1) + 2` positions.

The image settings are read from the checkpoint's `config.json`
(`vision_config`): the release has no processor file, and the pinned
transformers has no `deepseek_v41`. An image is enlarged to `min_pixels`
pixels, padded with gray to a multiple of the patch size (14), shrunk when its
span would exceed `max_image_tokens` (1024), scaled to [-1, 1], rounded to
bfloat16 and cut into patches, as the released `inference/image_processor.py`
does. The number of tokens of a sample is a function of the pixel sizes of its
images alone, so the length cache counts it from the `image_wh` of the image
blocks without reading the images; a sample whose image turns out to have
another size is refused at the runtime, and `VLMJsonlDataset` replaces it with
a fake sample and logs a warning. A cut by `max_length` may not fall inside an
image span.

`mm_token_type_ids` numbers the positions of a span 1 to 4 and text 0. These
are the reference's numbers (text -1, span 0 to 3) shifted by one: 0 has to
stay "text", because the field is padded with 0 when packs are concatenated.
Under sequence parallelism the padding at the end of the last stretch is -1,
which is no image either: the backbone tests `> 0`.

The collator `deepseek_v41_vl_sft_collator` concatenates the patches of a pack
(`pixel_values`, `[patches, 3, 14, 14]`) and their grids (`image_grid_thw`, rows
`1, h, w`), cuts the token types with the tokens, and checks every image span
against its patch grids after the truncation of the pack.

### 9.2 The vision tower and the aligner

`DeepseekV41VisionModel` is DeepSeek-ViT as the released `inference/vision.py`
computes it. Every patch of an image attends to every other patch of that
image; `cu_seqlens` keeps the attention inside the image, so the images of a
pack are encoded in one call. The position is a 2D rotary embedding (base
10000): along the table the angles come in pairs, the first of a pair growing
with the row of the patch and the second with its column; the table is laid on
both halves of a head dimension, and it restarts at the corner of every image.
The
RMSNorms keep float32 statistics. The MLP is a SwiGLU without biases, `w1`
holding the gate and the up projection.

`DeepseekV41Aligner` merges `downsample_ratio` patches to an edge into one
token of the width of the text backbone: an image whose grid is not a multiple
of the ratio is padded inside that image, `F.unfold` makes a token of each
square of patches, and a two-layer MLP with GELU projects them. The aligner
also carries the three learned delimiters of a span: `image_start`,
`image_end` and `image_newline`. Its forward gives out the delimiters with the
features (`AlignedImages`), as copies: they are parameters, the backbone writes
them into its row after the forward, and outside of a forward FSDP holds the
shard of the rank and has taken back what it gathered for it.

The modules keep the names of the checkpoint (`vision.*`, `aligner.*`,
`image_*`), so `from_hf` needs no per-model copy loop. For Muon, `wqkv`
declares one block per projection and `w1` one per gate and up
(`get_muon_split_sizes`, read when `MuonConfig.split_fused_projections` is on).

The blocks compile by default
(`DEEPSEEK_V41_VISION_COMPILE_CFG`, `fullgraph=False`), as the blocks of the
GLM-5.3 tower do, when a model is built outside the trainer or with
`FSDPConfig.torch_compile` true: with it false the trainer sets the compile
configuration of the whole model to false, the tower included. A compiled block
rounds differently from the eager one, on the CPU, which matters to the tests
(§9.5), and on the GPUs (§9.5). The example configuration leaves them eager.
`init_weights` reads the names of the blocks that `fully_shard` wrapped for
their recomputation through the name of the wrapper.

The weights of the RMSNorms are fp32 parameters (`fp32_param_names`): under
bfloat16 mixed precision the forward reads the float32 master instead of its
rounding to bfloat16. Nine in ten entries of the released weights lie between
0.1 and 0.42, where two neighbouring bfloat16 numbers are 4.9e-4 to 2e-3
apart, so a rounded weight would not reach the forward until many updates had
added up to half a gap. The recipes of AutoModel keep these norms in float32
too. A checkpoint that XTuner writes holds these `2L + 1` tensors in float32
and everything else of the tower in bfloat16.

### 9.3 The merge: the backbone embeds, then writes

The other vision-language models of XTuner hand the backbone `inputs_embeds`
and no `input_ids`. DeepSeek-V4.1 cannot take that: Engram hashes the token
IDs, and the layout of the attention is built from them. So the vision side
hands the backbone what it made of the images, `ImageEmbeddings`: the features
of the image tokens of the row, in the order of the tokens, and the three
delimiters. The backbone embeds the row, writes the features over the
embeddings of the image tokens and the delimiters over the markers
(`DeepseekV41._merge_images`), and only then re-lays the row out as §3.6 has
it. `DeepseekV41Config.vision_enabled` turns it on; `DeepseekV41BaseConfig`
turns it on for its text backbone whatever the text configuration says.

Three things in the backbone read the image spans:

- **The router.** The tokens of an image pick their experts with a correction
  bias of their own, `layers.*.ffn.gate.bias_vl` in the checkpoint: float32,
  one entry per expert, in every routed layer. The routers carry it as a
  float32 buffer when `vision_enabled` is on, which sets
  `NoAuxRouterConfig.vision_bias`. It starts at zero and is not updated: the
  release has `router_bias_update_speed` 0. The bias picks the experts and
  does not scale them.
- **Engram.** A token of an image is no token of an n-gram and gets no Engram.
  The token mask of the hash excludes the image spans (`CSA2State.image_mask`),
  so an image span ends every n-gram, as a document boundary does.
- **The checkpoint names.** `layers.N.gate.router.e_score_correction_bias_vl`
  maps to `layers.N.ffn.gate.bias_vl`. With images off, the text-only backbone
  tolerates that key, as it tolerates the vision side.

A pack without images runs the vision side on one empty patch, and every
tensor of the vision side is added to the embeddings as a zero. A row, or the
stretch of one that a rank holds, may read none of them; the zero keeps them
in the graph all the same, so that the backward pass of the vision side runs
wherever its parameters are, on every rank alike.

### 9.4 Sequence parallelism

Under `SP_SIZE` every rank holds the images of the whole row and reads what the
tokens of its own stretch take: the image tokens of a stretch are the same
tokens as in the whole row, at the same positions, so a token takes its feature
by its index in the whole row, whoever made it. `SequenceContext.raw_mm_token_type_ids`
carries the types of the whole padded row to every rank.

**The ranks share the images.** They are cut into one run of neighbouring
images per rank of the sequence-parallel group, the run with the most patches
as light as a cut into neighbouring runs can leave it (`vision_utils.image_shards`:
a binary search over the capacity of a run, the least under which the images
fit into the runs). Every rank runs the tower and the aligner on its run alone,
a rank without an image on an empty patch, so that the ranks run the
collectives of the vision side in the same order. The ranks all-gather their
features, padded to the same number of tokens, and cut the real parts out one
after the other, in the order of the ranks: those are the features of the whole
row (`_GatherImages`). `SequenceContext` leaves the patches on the CPU; a rank
moves its run to the GPU inside the tower.

The gradients are those of the whole row. The loss of a rank reads the features
of every run, so the backward of the gather reduce-scatters their gradient
with a sum, in float32: a rank gets what the loss of every rank contributed to
the tokens of its own run. FSDP then averages the gradients of the parameters
over the ranks as it does for any parameter, and the ranks' backward through
their own images, summed, is the backward of the whole row through all of them.
What differs from a rank encoding every image is the order of the additions in
the matrix products, which run over fewer patches.

`shard_images_over_sequence_parallel` on the vision config turns the sharing
off: every rank then encodes all the images of the row, which is the behaviour
of AutoModel with its frame sharding off. A row without images runs an empty
patch through the vision side on every rank, under both settings.

### 9.5 Against the references

All on the CPU, in FP32, on 2026-12-12, with the blocks of the tower eager.

The vision side (a tower of three blocks, a head of width 16) is the same as
AutoModel's, bit for bit. With the released weights (32 blocks) it is within
4.2e-7 relative of the released `inference/vision.py`, and the aligner within
2.7e-7; the 266 tensors of the vision side load bit for bit.

The whole model with images against AutoModel, on six rows, end to end: each
implementation runs its own vision side. The limits are those of §5: the logits
within 1e-4 relative L2 and with a cosine above 1 - 1e-6, a gradient tensor
within 1e-4 of the larger of its norm and 1e-5.

| Row | Logits, relative L2 | Text gradients, worst as a part of what is allowed | Vision gradients, worst |
|---|---|---|---|
| One document, two images | 1.6e-7 | 0.23 | 9.4e-8 |
| The same, with Engram | 1.3e-7 | 0.16 | 6.2e-8 |
| Three documents on compression boundaries | 1.5e-7 | 0.14 | 9.0e-8 |
| The same, with Engram and a right padding of 2 | 1.5e-7 | 0.10 | 5.8e-8 |
| Three documents, the third off a boundary | 1.5e-7 | 0.15 | 6.8e-8 |
| The same, with a right padding of 3 | 1.6e-7 | 0.19 | 5.8e-8 |

The last column is the relative L2 of a tensor whose norm is above the floor
and the difference over the floor below it. The two vision sides give the same
features bit for bit on these rows.

A row without images gives the logits of the text-only backbone bit for bit,
with the same weights. Two and four interpreters over gloo gave the loss, the
logits and the gradients of the whole row with its images, within the limits of
§3.13, with every rank encoding every image (2026-12-12, before the sharing of
§9.4 existed).

**A pitfall.** `e_score_correction_bias_vl` is a buffer that comes from the
checkpoint, and `MoE.init_weights` zeroed the bias of the text only. From
scratch it held whatever `torch.empty` had given, and the loss of the stretches
of a row under sequence parallelism then differed from the whole row's by 1e-4
to 3e-5 relative, differently on every run. `DeepseekV41.init_weights` zeroes
it, and a test holds both biases to zero after the initialization.

**The blocks are compiled, and for the whole process.** `BaseModel._compile_overwrite`
does not wrap the blocks of the model being built: it replaces `forward` on
the class, so that every block built afterwards in the process is compiled,
whatever its own configuration says. A compiled block rounds differently from
the eager one. With the same weights, on the six rows above: the features
differ by 1.1e-7 to 1.7e-7 relative from the eager ones, the logits of the
first row by 1.5e-6 relative L2, and the gradient of `layers.3.hc_attn_scale`
of that row, which cancels to a norm of 2e-6, by 1.9e-9 where the rule allows
1e-9. Two implementations that agree bit for bit when eager then seem to
disagree, and the first regression run said so: the test of the patches'
gradient of the vision tower failed at 1.2e-2 relative after the
vision-language tests had built a model in the same process, and passed alone.
Three things follow. The vision-language tests keep the blocks eager, whatever
ran before them (`eager_vision_blocks`). The test of the patches' gradient
takes a random upstream gradient, which does not cancel: 1.4e-7 relative with
the blocks compiled, bit for bit with them eager. And a comparison of this
model on the CPU is to be read with the compile state in mind.

**Two things FSDP showed, on the GPUs.** The delimiters were first handed to
the backbone as the parameters themselves. Outside of a forward a parameter
sharded by FSDP is the shard of the rank, and the write into the row failed on
a tensor that mixed a `DTensor` with plain tensors. Taken inside the forward of
the aligner, they were a view of what FSDP gathers for the forward and takes
back once it is over, and the write then read an empty storage. The aligner
gives out copies now, taken inside its forward. And `init_weights` reported
every parameter of the blocks as not initialized once `fully_shard` had wrapped
them for their recomputation: the names are read through the name of the
wrapper now.

**On the GPUs** (2026-12-15, one node of eight H200, with the norm weights of
the tower in float32 as above). The released weights are those of the first
four layers with their vision side, the data 64 samples over the three images
of the CI vision-language data with placeholder texts, eight packs of 8192
tokens an update, Muon at 3e-5, `EP_SIZE` 8, `SP_SIZE` 1, nothing saved
(`examples/v1/config/sft_deepseek_v41_vl.py`). The memory is the trainer's
record of PyTorch's peak allocated memory; no probe ran in these runs.

| What | Result |
|---|---|
| The flash attention against the eager one: one GPU, bfloat16, the small tower (2026-12-13) | the features of a pack of two images 1.35e-3 relative apart |
| The small model on eight GPUs (2026-12-13): bfloat16, FSDP, expert parallelism 8, the flash attention, every block and layer recomputed, images on half the ranks | every parameter of the tower and of the aligner has a finite gradient on every rank, and one that is not zero once summed over the ranks, on those whose row has no image too |
| The released weights, 20 updates, twice, on the stack as re-cut | loss 14.0025 to 10.5352 and 14.0025 to 10.5453; the mean of updates 11 to 20 is 10.882 and 10.888 against 13.010 and 13.009 of updates 1 to 10; gradient norm 32.49 and 32.50 at the first update, 42.1 and 41.9 at the last, 30.6 at the least; 116.9 and 116.8 GiB on the first rank, 118.4 on the largest of the eight; 15.2 and 16.1 s an update at the median (the first 84 s and 83 s) |
| The same with the blocks of the tower compiled (`FSDPConfig.torch_compile` true) | loss 14.0057 to 10.5299: the first loss 2.3e-4 relative from the eager runs', the first gradient norm 7.6e-3 (32.25 against 32.49 and 32.50); 116.8 GiB on the first rank, 118.4 on the largest of the eight; 14.6 s an update at the median; the first 85 s |

None of the three runs on the stack as re-cut took a spike of the gradient
norm (§9.7). The two eager runs are 4.9e-4 relative apart in the loss at the
median and 1.1e-3 at the most, with the same first loss and first gradient
norms 2.7e-5 apart; the compiled run is 3.1e-4 and 3.2e-4 from the two at the
median and 1.5e-3 at the most. The same three runs on the stack before the
re-cut, the same day, took the same peaks to 0.1 GiB and medians within 0.7 s
(15.9, 15.8 and 14.7 s; the first 115, 87 and 96 s), and two of them a spike
of the gradient norm (§9.7): the first eager run in its second update, and
the compiled run later. With a spike in one of them, the two eager runs were
2.0e-3 relative apart in the loss at the median and 1.2e-2 at the most. On
2026-12-13, before the norm weights were float32, two eager runs without a
spike were 5.8e-4 and 1.6e-3 apart, with the same first loss and first
gradient norms 2.9e-5 apart. A difference between two runs of this model over
twenty updates is to be read against 1e-3 relative in the loss, and a spike
makes runs part by ten times that. Compiling the blocks made an update faster
by 0.6 s to 1.5 s at the median on the stack as re-cut (14.6 s against 15.2
and 16.1 s), and by 0.1 s to 1.2 s over the four comparisons of the days
before (15.0 and 14.7 s against 15.1 to 15.9 s with the blocks eager).

**With the ranks sharing the images** (2026-12-15, one node of eight H200. The
three runs below were taken again after the re-cut, on a state of the stack
before the last of the review fixes were folded in; those change docstrings,
type annotations and one refusal this configuration does not meet, not the
sharing of the images. The peaks are the same to 0.1 GiB and the medians
within 4.1 %, and the four runs of the first configuration, two before and two
after, are within 1.21e-3 of each other in the loss at every update and within
9.9e-3 in the gradient norm, the two pairs of one code by 7.6e-4 and 6.5e-4 at
the most. Against the limits written down before the three runs—validity, the
loss within 1e-3 of the run before the re-cut at every update, the gradient
norm within 1e-2, the median time of an update within 10 %, the peak memory
within 2 GiB—four passed and the loss did not: the first run is 1.21e-3 from
its run before the re-cut at one update, over the 1e-3 the limit names, in a
run that took no spike of the gradient norm.) On the GPUs, the stretches of a
row of three images
give the loss of the whole row within 1e-3 relative and every gradient of the
vision side within the limits of §3.13
(`test_stretches_of_a_row_with_images_match_the_whole_row`). On the released
weights, the first four layers with their vision side, rows of 16384 tokens
with 10 to 75 images, eight packs an update, Muon at 3e-5, `SP_SIZE` 8, twenty
updates, three runs (two of one configuration and one with the `torch`
attention kernel), nothing saved:

| What | Result |
|---|---|
| An update at the median, over the updates 1 to 19 | 11.6 s, 11.5 s and 11.7 s, against 23.1 s, 22.2 s and 22.4 s of the same three runs with every rank encoding every image, and faster at every update. The forward and the backward go from 19.65 s to 8.15 s; the part of it that follows the images from 14.9 s to 2.5 s, one sixth and not one eighth: the slowest rank holds 13 % to 20 % of the patches of its row, one eighth shared evenly |
| The loss and the gradient norm of the twenty updates | within 7.7e-4 and 8.5e-3 relative of the runs without the sharing at every update, and within 1.15e-3 and 7.4e-3 of AutoModel with its frame sharding, which takes 10.5 s an update |
| The peak memory of a GPU, by the memory probe | 109.4 GiB, 109.4 GiB and 112.6 GiB, against 116.8, 116.8 and 119.9; no allocation retry, against 7, 11 and 7 |

The *memory probe* is the probe of the alignment runs, read on every rank
after every update: the peak memory PyTorch allocated since its last reading
(`torch.cuda.max_memory_allocated`) and the counters of the CUDA caching
allocator (`torch.cuda.memory_stats`). An *allocation retry* is one of them,
`num_alloc_retries`: an allocation that found no free block in the cache and
was made again once cached blocks had been freed, which holds the rank for a
fraction of a second.

What every rank's vision side read was recorded: in every forward the eight
ranks read each patch of the row once, and no rank read a whole row.

**Rows of 32768 tokens** (2026-12-15, the same weights and settings, seven
updates over 56 rows once each, with 22 to 150 images and 34,468 to 228,888
patches, nothing saved). They fit: 114.4 GiB at the peak by the memory probe
and 129.8 GiB reserved, no allocation retry, 2 GiB under the reserved size at
which the run on these rows failed in its first update with every rank
encoding every image (the reduction of the gradients could get no memory
there). An update takes 14.8 s to 18.3 s by the patches it reads, 0.47 to
1.77 million, at 2220 to 1790 tokens per second per GPU; the loss goes from
14.4034 to 13.5091 and the gradient norm from 30.39 to 38.06. The 64 losses
of the eight forwards of the first update, rank by rank, are those of that
run, to the last bit. The slowest rank holds at the most 15 % of the patches
of its row, and 13 % of the heaviest row's.

### 9.6 Tests

- `tests/datasets/test_deepseek_v41_chat.py`: image blocks in the chat layout,
  against the released `encoding.py`.
- `tests/datasets/test_deepseek_v41_image.py`: the sizing, the padding and the
  patches, against the released `inference/image_processor.py` and AutoModel.
- `tests/datasets/test_deepseek_v41_vl_tokenize_fn.py` and
  `tests/datasets/test_deepseek_v41_vl_collator.py`: the token counts of the
  cache and of the runtime, the truncation, the packs.
- `tests/model/test_deepseek_v41_vision.py`: the rotary embedding, the images
  of a pack, the merge of the aligner and the delimiters it gives out, the
  token count of the merge, the cut of the images into runs for the sequence
  parallel ranks (neighbouring, every image once, the largest run as light as
  a search through every cut makes it), the initialization under the wrapper
  of the recomputation, the fp32 declaration of the norm weights, the names,
  the loading, and the released weights (opt-in,
  `XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`). On a GPU (`gpu` mark), the flash
  attention against the eager one in bfloat16. On GPUs (`gpu` mark), that a
  norm reads its float32 master under FSDP in bfloat16 and that the loss
  reaches the norm weights through the recomputed blocks.
- `tests/model/test_deepseek_v41_vision_language.py`: what an image span
  becomes, the router bias, the checkpoint, the whole model against AutoModel
  (`XTUNER_TEST_AUTOMODEL_DIR`), and the row under sequence parallelism, with
  the images shared over the ranks and with every rank encoding all of them,
  on rows with fewer images than ranks and with more, and without any on the
  backbone without Engram. The
  blocks of the tower stay eager for the whole module (§9.5). On eight GPUs
  (`gpu` mark), a backward pass with images on half the ranks, and the
  stretches of a row with images against the whole row under the sharing.

### 9.7 Not done
- The sharing of the images with `SP_SIZE` 2 or 4 on the released weights, and
  the gradients of the text backbone tensor by tensor under the sharing:
  neither was run. Rows of 32768 tokens ran once, seven updates over their 56
  rows, on the released weights: they fit (§9.5). No run of AutoModel on these
  rows stood next to them, and they were not run a second time. Before the
  sharing existed,
  with every rank encoding every image, on eight GPUs in BF16 under FSDP and
  expert parallelism, with the limits of §3.13 and the trainer's reduction of
  the gradients after the backward pass, a row of one document with two images
  gave the loss, the logits and every gradient of the whole row, and so did
  rows of text; a row of three documents with two images missed the cosine
  limit on one mHC coefficient tensor (`layers.2.hc_ffn_fn`, 0.99987 where
  0.9999 is asked, a difference of 1.6 % of its norm, whose size 1.1e-3 is
  just over the floor), and on one rank of the eight on the first matrix of
  the aligner (`multi_modal_projector.w1.weight`, 0.99985). The loss and the
  logits of that row passed. A float32 gradient reduction changed neither. The
  mechanism is not located.
- The original node run exhausted memory when the language model gathered
  `layers.1.engram.embed.weight`. Its 384,006,168 rows of 256 BF16 values
  require 183.1 GiB in one buffer. Split tables now use the row writer in
  §3.11. The complete GPU export still needs validation. To request HF
  output in the VL example, set `HF_INTERVAL` and leave `DEBUG_SKIP_SAVE`
  unset or set it to `0`. Budget space for the other model weights in
  addition to the tables, and use a directory shared by all ranks.
- The vision side against AutoModel on GPUs.
- The gradient norm spikes in one update of some runs (§9.5), and it is not
  located: the trainer logs the norm of the whole gradient only. On
  2026-12-15, on the stack before the re-cut, 110.5 in the second update of
  the first eager run, where its neighbours are 32.5 and 31.5, and 55.3 in the
  twelfth update of the run with the blocks compiled; the three runs of the
  same configuration on the stack as re-cut took none. On 2026-12-13, 37.6 in
  the fourth update of the compiled run and none in two eager runs. The
  update is clipped, and the loss of the run goes on apart from that of a run
  without a spike.
- An update rule for the bias of the image tokens: the release has
  `router_bias_update_speed` 0, so there is none.
