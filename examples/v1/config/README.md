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
