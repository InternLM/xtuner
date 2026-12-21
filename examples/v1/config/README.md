# DeepSeek-V4.1-Flash SFT

Both [text](sft_deepseek_v41.py) and [vision-language](sft_deepseek_v41_vl.py) training read
`DEEPSEEK_V41_MODEL_PATH`. For text set `ALPACA_PATH`. For images set `VL_DATA_PATH` and
`VL_MEDIA_ROOT`. See the [model guide](../../../docs/design/model/deepseek_v41_flash.md)
for run commands and memory requirements.

## Four-layer DSpark smoke runs

Use the [text launcher](../scripts/sft_deepseek_v41_tiny.sh) or the
[image-text launcher](../scripts/sft_deepseek_v41_vl_tiny.sh) with the 4+3 checkpoint
described below. The four backbone layers retain the released width. Provide a training
environment with `torchrun` and set GPU visibility before launching.

```bash
export DEEPSEEK_V41_MODEL_PATH=/path/to/crop-4plus3
export ALPACA_PATH=/path/to/messages.jsonl
bash examples/v1/scripts/sft_deepseek_v41_tiny.sh

export VL_DATA_PATH=/path/to/image-messages.jsonl
export VL_MEDIA_ROOT=/path/to/images
bash examples/v1/scripts/sft_deepseek_v41_vl_tiny.sh
```

Both scripts run 20 steps on eight GPUs and train only the three DSpark stages.
They freeze the target model, use SP8 and EP8, and accumulate eight packed rows per
optimizer step. Each row samples up to 16 anchors with seed 101. The text launcher
packs up to 4,096 tokens per row and the image-text launcher packs up to 16,384.
Both examples tokenize JSONL records and pack them at runtime. A frozen-row comparison
requires its original token IDs, labels, document boundaries, image tensors and row order.

The launchers select Muon with a constant learning rate of `3e-5`, weight decay of
`0.01` and a 6 GiB optimizer offload budget per rank. They enable FP32 reductions and
the FP32 language head. Override settings such as `TOTAL_STEP`, `MTP_ANCHOR_SEED`,
`FP32_REDUCE` and `FP32_LM_HEAD` in the environment. Set `SPARSE_ATTN_BACKEND=torch`
for a checkpoint whose head count is incompatible with FlashMLA. Set `FREEZE_BACKBONE=0`
for joint training and budget additional memory for the target model and optimizer.

For two nodes, run the same command on each node with `NNODES=2`, a shared `WORK_DIR`,
the same reachable `MASTER_ADDR` and `MASTER_PORT`, and `NODE_RANK=0` or `1`. The two
data-parallel ranks process four rows each. Rank zero copies the configuration and
scripts to `WORK_DIR`. Each node writes a separate log. Saving is off by default.

`REFERENCE_NUMERICS=1` selects the model's comparison arithmetic and defaults the vision
tower to SDPA. Deterministic replay across different DP sizes also requires the ordered
gradient reductions described below. The launchers use the ordinary SFT trainer.

## Checkpoints

- Set `SNAPSHOT_INTERVAL` to keep a rolling training snapshot. Set `CHECKPOINT_INTERVAL` to
  keep regular training checkpoints. The VL example leaves saving off by default and requires
  an explicit `HF_INTERVAL` when requesting training checkpoints.
- Resume with `RESUME_FROM` pointing to a training checkpoint, or with `AUTO_RESUME=1` and
  the original `WORK_DIR`. Choose one. Keep the original HF source for frozen weights.
- An HF export contains model weights. Training state lives in the training checkpoints.
  The trainer also exports HF weights at the last step when saving is enabled. Use a shared
  filesystem and allow about 183 GiB per released BF16 Engram table plus the other weights.
  Async export writes the split tables during staging.

## Thinking and tool calls

Give each JSONL record a `messages` list. Set `thinking_mode` to `"thinking"` and put reasoning
in the assistant's `reasoning_content`. Use `tools`, assistant `tool_calls` and tool replies
with matching `tool_call_id` values. The VL entry also accepts images in tool replies.
The [chat example](../../../docs/design/model/deepseek_v41_flash.md) shows the full record.
A length limit keeps complete supervised replies and their images. Rows without a complete
training target are dropped.

## Muon resume

With `OPTIMIZER=muon` and `SWAP_OPTIMIZER=1`, DCP restores swapped moments into their
pinned CPU buffers. Set `SWAP_OPTIMIZER_GIB` for partial offload. The current run selects
which buffers stay on the host. The checkpoint format and the resume options above stay the same.

For joint training, leave enough room to update the largest matrices. Swapped AdamW
groups stage the two moments in matching row slices. Muon can split a local batch of
complete experts along expert boundaries before staging momentum. A single expert stays
intact, and batches that need communication keep the existing sharding plan. These
limits apply to temporary buffers on the accelerator. `SWAP_OPTIMIZER_GIB` sets the
host budget.

## Native DSpark draft training

Under BF16 FSDP, the backbone and draft layers carry the single-pass mHC mixing
coefficients in FP32 between blocks. The residual streams stay in the activation dtype.
The BF16 regression in `tests/model/test_deepseek_v41_mtp.py` exercises both ordinary
forward execution and activation checkpointing.
DSpark SDPA retains the input dtype of Q, K and V with a floating-point sink bias.

For a numerical comparison with unsharded BF16 training, set
`text_config.reference_numerics=True`, leave the two fixed projection block sizes at
zero and use `vision_config.attn_impl="sdpa"` on image inputs. Use the same FP32
matmul precision in both processes. Each SP rank pads selected projection inputs
to the packed row width and discards the extra rows before routing or attention.
This path also orders sparse slots, reduces mHC streams before the residual add,
and accumulates expert outputs sequentially in global expert order. DSpark builds
the shared branch first and gathers routed inputs in expert order so that repeated
tokens contribute gradients in a consistent order. The backbone and DSpark
both compile the shared and routed SwiGLU expressions on CUDA. This keeps the
same rounding at the BF16 boundary even when the backbone is frozen.
The routed backward uses Triton to accumulate each FP32
router derivative in 512-column tiles, four rows per program. The first call
may take longer to compile and the padded projections increase memory use.
In this mode DSpark computes a mean per microbatch and multiplies by its
fraction of the total loss weight, accounting for SP replicas. This matches
the arithmetic of an independent row-by-row reference replay. Normal
training divides local sums by the global denominator directly. Check
uneven supervision counts because the two expressions round differently.

Cross-rank reductions and optimizer updates need independent checks. Setting
`grad_norm_dtype="float64"` keeps the norm in FP64 until clipping. A diagnostic
runner can also set the language model's `replica_reduce_dtype` to
`torch.float64` for full replicas and use `replicated_inputs=True` on the
DSpark torch all-to-all dispatchers. Use the latter only for synchronous
replicated training with identical inputs, routing and downstream gradients
on all EP ranks, routing weights applied inside the activation, and no expert
TP. It checks counts, rows and weights before merging copies, then restores
the communication layout. Both options are off by default. Replaying a
particular DP accumulation order requires separate communication hooks in
the runner. These controls add synchronization, memory use and communication.

Packed CSA² rounds the row width up to a whole compression group after aligning
the documents. The input width is a lower bound. Padding never becomes a DSpark
anchor or a prediction target. Sequence-parallel ranks with no real tokens keep
an invalid stretch for collective operations.

With Muon, the Markov lookup uses the embedding group's learning rate and
weight decay. Set `embed_weight_decay=0.0` to match the NeMo Dion embedding
group. The Markov output projection and confidence projection both use Muon.
When switching from the older draft grouping, load the model weights and start
fresh optimizer state. The previous AdamW moments belong to different groups.

Running either Python configuration directly leaves DSpark off by default. Set `ENABLE_MTP=1` for a source checkpoint
containing the native `mtp.*` stages, a compatible layer schedule and target layer IDs.
`MTP_NUM_ANCHORS` controls the number of anchor positions per packed row and defaults to 16.

| Mode | Environment | Trainable modules |
| --- | --- | --- |
| Target only | `ENABLE_MTP=0` | Text model and, in VL, the vision tower and aligner |
| Joint | `ENABLE_MTP=1` | Target model plus the native drafter |
| Draft only | `ENABLE_MTP=1 FREEZE_BACKBONE=1` | Only the drafter, including on image rows |

The examples freeze the Engram tables by default in the first two modes. The drafter uses
image-conditioned hidden states. It predicts supervised text within each document.
An HF export made with the drafter off omits its weights. Use a checkpoint containing the
draft layers to enable them again.

To exercise both entries with the first four backbone layers and all three draft stages,
run the converter from the repository root with a fresh destination.

```bash
python xtuner/tools/model_converters/make_deepseek_v41_crop.py \
    --source "$RELEASE" --save "$CROP" --layers 4 --vision --mtp-target-layers 1 2 3
export DEEPSEEK_V41_MODEL_PATH="$CROP" ENABLE_MTP=1
```

The release reads features from layers 37, 38 and 39. The crop uses layers 1, 2 and 3
(zero-based) and preserves the original draft weights. This changes their inputs, so use
the crop for training checks and the full checkpoint for quality measurements.
