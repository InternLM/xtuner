# DeepSeek-V4.1-Flash SFT

Both [text](sft_deepseek_v41.py) and [vision-language](sft_deepseek_v41_vl.py) training read
`DEEPSEEK_V41_MODEL_PATH`. For text set `ALPACA_PATH`. For images set `VL_DATA_PATH` and
`VL_MEDIA_ROOT`. See the [model guide](../../../docs/design/model/deepseek_v41_flash.md)
for run commands and memory requirements.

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

Both examples leave DSpark off by default. Set `ENABLE_MTP=1` for a source checkpoint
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
