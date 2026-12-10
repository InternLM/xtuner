# Qwen3.8-27B integration design (dense 27B, Qwen3.5 architecture)

## 1. What the model is

`Qwen/Qwen3.8-27B` — `model_type: "qwen3_5"`, architecture `Qwen3_5ForConditionalGeneration`,
revision `1d4bf0f2`. It is the dense sibling described in
[`qwen3_5_dense_4b.md`](qwen3_5_dense_4b.md) at the 27B scale; `Qwen/Qwen3.5-27B` has the same
towers and weights layout.

| Tower | Shape |
|-------|-------|
| Vision (`model.visual.*`) | depth 27, hidden 1152, intermediate 4304, no DeepStack |
| Projector (`model.visual.merger`) | vision_hidden 1152 → text_hidden 5120 |
| Text (`model.language_model.*`) | dense, 64 layers, hidden 5120, 24 q-heads / 4 kv-heads / head_dim 256, `intermediate_size` 17408, linear attention 48 value heads / 16 key heads |
| MTP (`mtp.*`) | 1 full-attention MTP layer: 15 weights |

Against Qwen3.5-27B the `config.json` only adds optional fields with no XTuner counterpart
(`bos_token_id`, `pad_token_id: null`, `output_gate_type: "swish"`, a redundant
`partial_rotary_factor`) and drops the empty `mlp_only_layers`. The tokenizer gains seven
audio / TTS tokens; the chat template differs (see §4).

## 2. Size config

Two new classes, no new model code:

- `Qwen3_5_VLTextDense27BConfig` (`xtuner/v1/model/dense/qwen3_5_text.py`) — the 27B text tower.
- `Qwen3_5_VLDense27BConfig` (`xtuner/v1/model/compose/qwen3_5/qwen3_5_config.py`) — the default
  `Qwen3_5_VisionConfig` (already depth 27 / 1152 / 4304) plus a 5120-wide projector.

Registered as `qwen3.8-vl-27b` and `qwen3.5-vl-27b`. `get_model_config_from_hf` still does not
dispatch `model_type: qwen3_5`; as for the other Qwen3.5 sizes, configs are instantiated directly.

## 3. Dense MTP

`main` (#2390) builds a **frozen** Dense MTP block, so that load, export and rollout publication
keep the `mtp.*` tensors, and rejects `frozen=False`: the block never runs and training uses the
backbone loss only. This PR lifts that restriction and adds the MTP loss. The generic `MTPLayer` /
`MTPBlock` never depended on the decoder layer type, so the change is the model-level wiring,
mirroring `MoE`:

| Concern | Where | Note |
|---------|-------|-------|
| Config | `TransformerConfig.mtp_config: MTPConfig \| None` | rejected on `head_config.type="value_head"` |
| Build | `Dense.build_mtp_block(config, mtp_config)` | decoder type pinned by the model family (`Qwen3_5_VLTextDense.mtp_decoder_layer_type = "full_attention"`), else the **last** decoder layer's type |
| Loss contexts | `Dense.build_loss_ctx_batch` | per-depth `MTPLossContext`, or one `MTPE2ETVLossContext`; the two keys exist only while MTP training is enabled (a frozen or absent block leaves the backbone contexts untouched, as on `main` and for `MoE`) |
| Forward | `Dense._mtp_forward` | input is the last decoder layer's output **before** the final norm; `mtp_loss` is a separate output field, which `_get_total_loss` sums like the MoE auxiliary losses. `Dense.forward` and `Qwen3VLTextDense.forward` (the forward the Qwen3.5 dense towers inherit) both call it: **a Dense subclass that overrides `forward` must add the call and return `DenseModelOutputs`**, otherwise the MTP block trains nothing while the step still "runs". |
| Sharding | `Dense.fully_shard` | a trained block: MTP layers are sharded after `lm_head`; outside the recompute budget (they are the last units), except a shared-weight head, which always recomputes. A frozen block: one unit that is never run, as on `main` |
| Checkpoint keys | `Dense.to_hf_key_list` + `dense_mtp_hf_keys` (`dense/dense.py`) | the model family's `Dense._mtp_hf_keys` goes first (Qwen3.5 requires a single physical MTP layer); otherwise `mtp_block.layers.{i}.decoder_layer.X` → `mtp.layers.{i}.X`, `enorm` / `hnorm` / `eh_proj` / `final_layernorm` → `pre_fc_norm_embedding` / `pre_fc_norm_hidden` / `fc` / `norm`; both are routed before the backbone rules, so Dense subclasses are untouched |

`MTPLayer` and `MTPBlock` now read the routing outputs with `.get()`: a `DenseDecoderLayer`
reports hidden states only.

Not covered: intra-layer micro-batching (`Dense` does not support it), an MTP layer whose decoder
layer is a linear-attention layer (no checkpoint needs it), RL weight publication for a trained
dense MTP block (the frozen one is covered by #2390).

With `mtp_config=None` (every existing dense config), nothing changes: no block, no forward, and
the `mtp.*` checkpoint tensors stay unexpected on a strict load.

## 4. Chat template and data path

- **`qwen3.8-vl`** (`xtuner/v1/data_proto/messages/qwen38_chat.py`) renders the official
  `chat_template.jinja`. `reasoning_effort` accepts the official levels (`xhigh` / `medium` / `low`)
  and the in-house labels `max` / `high` (mapped to `xhigh` / `medium`).
- `OpenaiTokenizeFunctionConfig` and `Qwen3VLTokenizeFnConfig` expose `reasoning_effort`,
  `preserve_thinking`, `literal_special_tokens` and `keep_mid_system_messages` for this template;
  the rendering options are part of the cache hash. The defaults follow the choices of the in-house
  agent-data owners and match what the upstream Qwen3.5 and GLM-5.3-Flash renderers do without any
  option: history thinking is kept, a system message after the first turn is rendered in place, and
  control-token spellings inside caller text are plain text. Passing `False` restores the official
  contract for each of the last two (the official template rejects such a conversation, and the stock
  tokenizer turns such a spelling into a control id).
- `literal_special_tokens` follows the rule the GLM-5.3-Flash pipelines use on all three sides
  (xtuner #2208, LMDeploy #5062, the literal-safe tokenizer shipped in the GLM-5.3-Flash model
  directory): only tags written by the template are control ids, and every caller-supplied string is
  encoded as ordinary text in one BPE run between genuine controls. The renderer marks the system,
  user and tool text, the assistant content and reasoning, the tool definitions, the function names
  and the parameter keys as caller-supplied; the media placeholders (and their ``Picture N:`` labels)
  are template-written and keep their ids, which the VL pipeline relies on to expand the images. The
  inference counterpart for Qwen3.8 (a literal-safe tokenizer in the model directory and an output
  parser that works on token ids) does not exist yet; without it the engine tokenizes such spellings
  as control tokens.
- `Qwen3VLTokenizeFunction` collects media from **every** role for the Qwen3.5 and Qwen3.8
  templates (agent tool results carry screenshots) and decodes base64 data URIs in memory.

## 5. Verification

CPU (done):

- Meta-device key and shape coverage against the checkpoint: text tower 851 / 851, compose
  1184 / 1184 without MTP and 1199 / 1199 with `mtp_config`.
- `tests/model/test_dense_mtp.py`: the depth-1 MTP loss equals a reference that re-walks the
  model's modules, for both `Dense.forward` and `Qwen3VLTextDense.forward`; gradients reach the
  block; frozen MTP trains nothing; key mapping.
- `tests/datasets/test_qwen38_chat.py`: text and token ids equal the official render on every
  template branch; labels are checked by an oracle built from the token ids alone.
- `tests/datasets/test_qwen38_vl_tokenize_fn.py`: tool-message images through cache and runtime.

GPU (H200, done):

- `test_decoder_layer_bitwise_parity`: layers 3 (full attention) and 0 (linear attention) match
  HF bitwise on output, loss and `dL/dx`. This needed a fix in the shared test helper
  `materialize_submodule`, which loaded the HF `lm_head` from the tied embedding for every
  Qwen3.5 size; the 27B checkpoints are untied.
- `test_save_hf_round_trip`: strict load with MTP, FSDP over 4 ranks, `save_hf`, then all 1199
  tensors `torch.equal` to the checkpoint and identical key sets.
- One training-style step on the real model (4-rank FSDP, real agent sample): `lm_loss` 0.245,
  MTP loss 0.381 before the 0.1 scaling, all 15 MTP parameters receive gradients.
- `examples/v1/config/sft_qwen3p8_dense27b.py`, 8 steps on 8 GPUs, `DEBUG_SKIP_SAVE=1`, compile off,
  8192-token packs, with `SP_SIZE` set to 1, 2 and 4: text mode (LM loss 0.27–0.80, MTP loss
  0.033–0.098) and image mode with `babyvision` for 2 and 4 (LM loss 0.36–0.49, MTP loss
  0.049–0.070, ~1900 image tokens per pack).
- Sequence parallelism and the MTP loss: the per-step losses of the runs above cannot be compared
  with each other, because the sampler hands out different packs once the data-parallel size
  changes. The comparison was therefore made on fixed input: the same 8 packs (one agent sample
  each) forwarded once per `sp_size`, with every data-parallel group holding the same pack, so that
  the reduced loss is the loss of that pack. Against `sp_size=1`, `sp_size=2` and `sp_size=4` agree
  within 1.0 % on the LM loss and 0.8 % on the MTP loss for every pack, with either sign, and
  within 0.3 % / 0.1 % on the mean over the 8 packs — the pattern of bf16 reduction-order
  differences, not of a missing or double-counted piece of the loss.

Not exercised: a frozen MTP block under FSDP and checkpoint / resume with MTP (checked by reading
the code only), image data in **tool** messages inside a training step (those samples need packs of
90k+ tokens; they are covered up to the tokenize function), `MODEL_COMPILE=1`, the `e2e_tv` loss and
`share_weights` MTP on GPU, Muon, multi-node, RL weight publication.
