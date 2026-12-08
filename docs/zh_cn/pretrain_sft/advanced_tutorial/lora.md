# LoRA 微调

LoRA（Low-Rank Adaptation，低秩适配）冻结预训练权重，只在部分线性层旁边加一对小矩阵（`lora_A`、`lora_B`）来学习任务。以 Qwen3.5-4B 为例，`rank=16` 时可训练参数约占语言模型的 0.7%，优化器状态也只为这部分分配，适合给多个任务各存一份适配器、或者显存放不下全量训练的场景。

## 开启方式

`lora_cfg` 配在语言模型的配置上，完整示例见 `examples/v1/config/sft_qwen3p5_lora.py`：

```python
from xtuner.v1.module.lora import LoRAConfig

model_cfg.text_config.lora_cfg = LoRAConfig(rank=16, lora_alpha=32)
```

数值上与 PEFT 一致：`y = base(x) + (lora_alpha / rank) * B(A(x))`，`lora_B` 初始化为 0，所以未训练的适配器不改变模型输出。XTuner 的 LoRA 层与 `peft.tuners.lora.Linear` 在给定相同 A、B 时输出逐位相等，`tests/module/test_lora.py` 里有这条对照。

| 字段 | 默认值 | 含义 |
| -- | -- | -- |
| `rank` | 必填 | 适配器的秩，即 A、B 的中间维度，必须大于 0 |
| `lora_alpha` | 必填 | 缩放系数为 `lora_alpha / rank`，必须大于 0 |
| `target_modules` | `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`、`in_proj_qkv`、`in_proj_z`、`out_proj` | 被包裹的线性层。按模块名的最后一段匹配，规则与 PEFT 的 `target_modules` 相同；默认值在 PEFT 的 7 个之外多了 Qwen3.5 线性注意力层的 3 个投影 |
| `lora_dropout` | `0.0` | 适配器输入的 dropout，取值 0 到 1。启用激活重计算时会自动保存随机数状态，保证重算时用的是同一份 dropout 掩码 |
| `lora_A_init` | `"kaiming"` | `lora_A` 的初始化，`"kaiming"` 与 PEFT 相同，`"xavier"` 是 Automodel 的选择 |
| `trainable_modules` | `()` | 额外保持可训练的模块，按模块路径的后缀匹配，例如 `("norm",)` 会命中所有以 `norm` 结尾的模块，包括每层的 `q_norm`、`k_norm` |

## 作用范围

- 只作用于配置所在的模型。VLM 把 `lora_cfg` 配在 `text_config` 上时，语言模型内除适配器外全部冻结；视觉塔和投影层沿用 `freeze_vision`、`freeze_projector` 的取值，默认仍可训练，只想训练适配器时把两者设为 `True`。
- 不会打开已经显式冻结的部分。例如 `mtp_config.frozen=True` 时，MTP 层上的适配器同样是冻结的。
- MoE 的路由专家不是普通线性层，默认的 `target_modules` 只命中注意力和共享专家。
- 线性注意力层的投影名字与全注意力层不同。Qwen3.5 有四分之三的层是线性注意力，它们的投影 `in_proj_qkv`、`in_proj_z`、`out_proj` 已在默认值里；其它模型的线性注意力层若用了别的名字，需要显式列出。MLA 还有 `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`。直接读取权重做吸收计算的 `kv_b_proj` 暂不支持。模型构建时日志会打印实际被包裹的层名和数量。

## 保存、重载与合并

`save_hf` 保存的 HF 格式检查点同时包含基座权重和适配器，适配器的键名与 PEFT 相同（如 `...down_proj.lora_A.weight`）。用同一份配置 `from_hf` 即可恢复适配器继续训练；加载不含适配器的原始检查点时，适配器会被重新初始化。检查点里只有一半适配器（只有 `lora_A` 或只有 `lora_B`）时会报错，不会被悄悄补成一份新的。

训练器的 DCP 检查点（`checkpoint_interval`）默认不收冻结的参数（`dcp_ignore_frozen_params=True`），因此里面是适配器和它们的优化器状态；续训（`auto_resume=True`）时基座先从 `load_from` 加载，再恢复适配器。优化器不需要为 LoRA 另做配置：AdamW 和 Muon 都只收 `requires_grad` 的参数，Muon 把 `lora_A`、`lora_B` 当作普通矩阵处理。

训练结束后可以把适配器折进基座权重，导出一份不带适配器的普通模型：

```python
model.language_model.merge_lora()  # 纯语言模型直接调用 model.merge_lora()
model.save_hf(out_dir)
```

折进去的结果按基座权重的数据类型舍入。bf16 的相对分辨率约为 4e-3，比这还小的更新只会部分保留，所以更新幅度很小的适配器用“基座 + 适配器”推理更精确。量级参考（Qwen3.5-27B 上实测）：更新约为基座权重的 3e-5 时，舍入改动的量和更新本身一样大；约为 3e-3 时占三成，约为 3e-2 时占 5%。合并后模型不能再训练。

## 限制

- `freeze_language=True` 不能与 `text_config.lora_cfg` 同时使用。
- FP8 线性层和直接读取权重做吸收计算的 `kv_b_proj` 不能作为 LoRA 目标。
- RL 训练的权重同步、导出为 PEFT 格式的适配器目录暂不支持。
