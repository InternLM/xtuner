# LoRA Fine-tuning

LoRA (Low-Rank Adaptation) freezes the pretrained weights and learns the task with a pair of small matrices (`lora_A`, `lora_B`) next to some of the linear layers. For Qwen3.5-4B with `rank=16`, the trainable parameters are about 0.7% of the language model and optimizer states are allocated for them only, which suits keeping one adapter per task or settings where full fine-tuning does not fit in memory.

## How to enable it

`lora_cfg` goes on the language model's config; `examples/v1/config/sft_qwen3p5_lora.py` is a complete example:

```python
from xtuner.v1.module.lora import LoRAConfig

model_cfg.text_config.lora_cfg = LoRAConfig(rank=16, lora_alpha=32)
```

The numerics are PEFT's: `y = base(x) + (lora_alpha / rank) * B(A(x))`, with `lora_A` initialized the way `nn.Linear` initializes its weight and `lora_B` initialized to zero, so an untrained adapter does not change the model's output. Given the same A and B, XTuner's LoRA layer is bitwise equal to `peft.tuners.lora.Linear`; `tests/module/test_lora.py` checks it.

| Field | Default | Meaning |
| -- | -- | -- |
| `rank` | required | The rank of the adapter, i.e. the inner dimension of A and B; must be positive |
| `lora_alpha` | required | The scaling is `lora_alpha / rank`; must be positive |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj` | The linears to wrap. Matched against the last component of the module name, as PEFT's `target_modules` does; the default adds the three projections of Qwen3.5's linear-attention layers to PEFT's seven |
| `lora_dropout` | `0.0` | Dropout on the adapter's input, between 0 and 1. With activation recompute the RNG state is saved, so the recomputation uses the dropout mask of the first forward |
| `trainable_modules` | `()` | Modules that stay trainable as well, matched by the suffix of the module path, e.g. `("norm",)` matches every module whose name ends with `norm`, including each layer's `q_norm` and `k_norm` |

## What it covers

- It only applies to the model whose config carries it. For a VLM with `lora_cfg` on `text_config`, everything but the adapter is frozen inside the language model; the vision tower and the projector follow `freeze_vision` and `freeze_projector` and are trainable by default. Set both to `True` to train the adapter alone.
- What was explicitly frozen before stays frozen. With `mtp_config.frozen=True`, the adapters on the MTP layers are frozen as well.
- The routed experts of a MoE are not plain linear layers, so the default `target_modules` only matches the attention and the shared experts.
- Linear-attention layers name their projections unlike the full-attention layers. Three out of four Qwen3.5 layers are linear attention, whose projections `in_proj_qkv`, `in_proj_z` and `out_proj` are part of the default; a model whose linear attention uses other names needs them listed. MLA also has `q_a_proj`, `q_b_proj` and `kv_a_proj_with_mqa`. The absorbed `kv_b_proj`, whose base weight is read directly, is not supported. When the model is built, the log lists the names and numbers of the wrapped layers.

## Saving, reloading and merging

The HF-format checkpoint written by `save_hf` holds the base weights and the adapter, the adapter keys being PEFT's (e.g. `...down_proj.lora_A.weight`). `from_hf` with the same config restores the adapter for further training; loading the original checkpoint, which has no adapter, initializes it. A checkpoint that holds only half of an adapter (`lora_A` without `lora_B` or the other way round) is an error; it is not silently completed with a fresh one.

The trainer's DCP checkpoints (`checkpoint_interval`) leave frozen parameters out by default (`dcp_ignore_frozen_params=True`), so they hold the adapters and their optimizer state; on resume (`auto_resume=True`) the base is loaded from `load_from` first and the adapters are restored after it. The optimizer needs no LoRA-specific setting: AdamW and Muon both take the `requires_grad` parameters, and Muon treats `lora_A` and `lora_B` as ordinary matrices.

After training, the adapter can be folded into the base weights to export a plain model:

```python
model.language_model.merge_lora()  # model.merge_lora() for a text-only model
model.save_hf(out_dir)
```

The folded weight is rounded to the base weight's dtype. bf16 resolves about 4e-3 relative, so an update below that is only partly kept: for a small adapter, serving the base and the adapter separately is more precise. As a rule of thumb (measured on Qwen3.5-27B): with the update about 3e-5 of the base weight, rounding moves as much as the update itself; at about 3e-3 of the base it moves 30% of it, at about 3e-2 5%. After merging there is no adapter left to train.

## Limitations

- `freeze_language=True` cannot be combined with `text_config.lora_cfg`.
- Float8 linears and the absorbed `kv_b_proj`, whose base weight is read directly, cannot be LoRA targets.
- An RL training worker refuses a model with `lora_cfg` when it is configured: its weight sync does not publish adapters. Exporting a PEFT-format adapter directory is not supported either.
