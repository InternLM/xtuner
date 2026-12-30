# 损失函数

强化学习的损失函数通常包含 policy loss，用来优化当前策略；也可以包含 KL loss，用来限制当前策略过度偏离参考策略。这里以 GRPO Loss 为例介绍 XTuner 当前的 RL Loss 机制。

## GRPOLoss

XTuner 中的 RL loss 仍然由 `LossConfig` 和 `LossContext` 两个核心组件组成。GRPO Loss 对应 [`GRPOLossConfig`](xtuner.v1.rl.loss.GRPOLossConfig) 和 [`GRPOLossContext`](xtuner.v1.rl.loss.GRPOLossContext)。当前接口中，训练样本先由 `GRPOLossConfig.build()` 转成 `GRPOLossContext`，再由 `GRPOLossContext.build_batches()` 在一个梯度累积 batch 内完成全局校准。

下面是一个最小示例：

```python
import torch
import torch.nn as nn

from xtuner.v1.rl.loss import GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.utils import gather_logprobs

emb = nn.Embedding(10, 4)
head = nn.Linear(4, 10, bias=False)

input_ids = torch.randint(0, 10, (1, 5))
shifted_labels = input_ids[:, 1:]
hidden_states = emb(input_ids[:, :-1])
advantages = torch.tensor([[0.5, 0.5, -0.5, -0.5]], dtype=torch.float32)

with torch.no_grad():
    logits = head(hidden_states)
    old_logprobs = gather_logprobs(logits, shifted_labels)

loss_cfg = GRPOLossConfig(
    policy_loss_cfg=dict(
        cliprange_high=0.2,
        cliprange_low=0.2,
        loss_type="vanilla",
    ),
    use_kl_loss=False,
    mode="chunk",
    chunk_size=1024,
)
loss_ctx = loss_cfg.build(
    {
        "shifted_labels": shifted_labels,
        "advantages": advantages,
        "old_logprobs": old_logprobs,
    }
)
assert loss_ctx is not None
loss_ctx = GRPOLossContext.build_batches([loss_ctx])[0]

loss, _ = loss_ctx.forward(hidden_states, head.weight)
loss.backward()
```

### GRPOLossConfig

`GRPOLossConfig` 继承自 [`BaseRLLossConfig`](xtuner.v1.rl.loss.BaseRLLossConfig)，而 `BaseRLLossConfig` 又继承自 `CELossConfig`。因此 GRPO Loss 的有效配置项由 RL loss 配置和基础 CE loss 配置共同组成：

```python
class GRPOLossConfig(BaseRLLossConfig):
    policy_loss_cfg: dict[str, Any]
    use_kl_loss: bool = False
    kl_loss_coef: float = 0.001
    kl_loss_type: Literal["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"] | None = None
    rollout_is: RolloutImportanceSampling = RolloutImportanceSampling()
    ignore_idx: int = -100
    mode: Literal["eager", "chunk", "liger"] = "eager"
    chunk_size: int | None = 1024
    loss_reduction: Literal["token", "sample"] = "token"
```

- `policy_loss_cfg` 配置 policy loss。`loss_type` 选择下面两种内置实现，也可以写成 `模块.函数` 的导入路径来挂自定义函数。
- `use_kl_loss`、`kl_loss_coef` 和 `kl_loss_type` 控制是否叠加 KL loss。开启 KL loss 时，训练 worker 需要提供参考模型产生的 `ref_logprobs`。
- `rollout_is` 是 rollout importance sampling 配置，用于根据 rollout 阶段和训练阶段的 logprob 差异过滤或重加权样本。
- `ignore_idx` 表示不参与 loss 的 label id，默认是 `-100`。
- `mode` 和 `chunk_size` 控制 loss 的计算方式。RL 训练中常用 `mode="chunk"` 来降低显存占用。

两条 Trial 分别有 3 个和 1 个监督 token。过滤前，默认的 `loss_reduction="token"` 分配 75% 和 25% 的权重，`loss_reduction="sample"` 各分配 50%。训练器在组内按 session ID 合并分段，缺失时使用 rollout ID，两者都缺失时每段独立计算。同一 Trial 的所有分段必须在同一个优化步内。

Trial 长度和非空 Trial 数在 rollout IS 前确定。被拒绝的 token 对策略损失和 KL 损失均贡献零，IS 倍率只作用于策略项。直接调用 `build` 时，sample 模式需要传入与 `shifted_labels` 对齐的 `trial_grad_tokens`，监督位置填该 Trial 的监督 token 总数，忽略位置（`-100`）填零。

### Policy Loss

`policy_loss_cfg["loss_type"]` 从 `xtuner/v1/rl/loss/loss_fn.py` 取出策略损失。GRPO、OREAL 和蒸馏共用这一组实现，未写 `loss_type` 时默认是 `vanilla`。两种实现的输入都是当前策略 `log_prob`、旧策略 `old_log_prob`、token `advantages` 和 token `loss_weights`。返回值是加权后的标量，权重已经包含 loss context 里的全局校准。

两种损失共用这些配置：

| 字段 | 是否必填 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `cliprange_low` | 是 |  | 重要性比的下截断 |
| `cliprange_high` | 是 |  | 重要性比的上截断 |
| `clip_ratio_c` | 否 | `3.0` | `vanilla` 的负优势封顶常数，也是 `pg_mask` 的阈值 |
| `log_prob_diff_min` | 否 | `-20.0` | log 重要性比的下界 |
| `log_prob_diff_max` | 否 | `20.0` | log 重要性比的上界 |

两种损失都先得到重要性比，再把它截断：

```text
ratio = exp(clamp(log_prob - old_log_prob, log_prob_diff_min, log_prob_diff_max))
clipped_ratio = clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)
```

#### `vanilla`

`vanilla` 是 PPO clipped surrogate，并在负优势上做 dual-clip。

```text
pg_losses1 = -ratio * advantages
pg_losses2 = -clipped_ratio * advantages
clip_pg_losses1 = max(pg_losses1, pg_losses2)
pg_losses3 = -clip_ratio_c * advantages
clip_pg_losses2 = min(pg_losses3, clip_pg_losses1)
pg_losses = clip_pg_losses2 if advantages < 0 else clip_pg_losses1
loss = sum(pg_losses * loss_weights)
```

`advantages >= 0` 时，损失等于 `-min(ratio, clipped_ratio) * advantages`。重要性比超过 `1 + cliprange_high` 后不再继续增大更新。`advantages < 0` 且 `ratio` 很大时，普通 PPO 的损失会随 `ratio` 一直变大；dual-clip 把它限制在 `clip_ratio_c * abs(advantages)`。

#### `mask_pg`

`mask_pg` 用截断后的重要性比给当前 logprob 加权。`ratio > clip_ratio_c` 的 token 由 `pg_mask` 排除，不计入损失。

```text
pg_mask = 1[ratio <= clip_ratio_c]
loss = sum(-loss_weights * advantages * clipped_ratio * log_prob * pg_mask)
```

### GRPOLossContext

`GRPOLossContext` 中实际参与计算的数据保存在 [`GRPOLossKwargs`](xtuner.v1.rl.loss.GRPOLossKwargs) 中。它继承自 [`BaseRLLossKwargs`](xtuner.v1.rl.loss.BaseRLLossKwargs)，主要字段包括：

- `shifted_labels`：右移后的 label，形状通常为 `[batch, seq_len]`。
- `advantages`：每个 token 对应的 advantage，形状需要与 `shifted_labels` 对齐。
- `old_logprobs`：旧策略在训练 token 上的 logprob，GRPO policy loss 必需。
- `rollout_logprobs` 和 `is_weights`：rollout importance sampling 相关字段。
- `ref_logprobs` 和 `kl_loss_weight`：KL loss 相关字段，仅在 `use_kl_loss=True` 时需要。
- `GRPOLossContext.build_batches()` 按所选方式计算 `policy_loss_weight`。仅 token 模式记录 `global_grad_tokens`。

当前接口中不再使用旧版输入项结构，也不再实现旧版批处理 kwargs 构造接口。对应关系如下：

```python
loss_ctx = loss_cfg.build(data)
loss_ctx = GRPOLossContext.build_batches([loss_ctx])[0]
loss, extra_info = loss_ctx.forward(hidden_states, head_weight)
```

```{hint}
什么是全局校准？可以参考 [预训练/SFT loss 文档](../../pretrain_sft/advanced_tutorial/loss.md) 中的全局校准说明。
```

## 自定义 RL 损失的逐 token 字段

发布样本时可以为每个附加信号传入一个命名数组。与 `extra_fields` 不同，这些数组会随标签一起打包和做序列并行切分。

```python
state.set_training_fields(
    input_ids=ids,
    labels=labels,
    logprobs=logprobs,
    aux_token_fields={"turn": turn_ids},
)
```

键必须是非空字符串，值是一维列表或 NumPy 数组，覆盖包含提示词在内的**全部**输入 token。列表按 NumPy 规则推断类型。支持 bool、uint8、int8/16/32/64 和 float16/32/64。同一训练批次的所有样本必须使用相同的键和类型。省略参数会清空此前发布的字段。

只有 `PackSpec.loss_keys` 请求 `"aux_token_fields"`（或为 `None`）时 pack 才物化 `aux_token_fields` 字典；批次声明了 schema 时训练 actor 会自动请求。使用 `BaseRLLossConfig.build` 或 `DistillationLossConfig.build` 的自定义损失可以读取 `loss_kwargs.aux_token_fields["turn"]`，其形状和设备与 `shifted_labels` 一致。每个样本先去掉首项再打包，打包和序列并行补齐的位置均填零，纯填充的 rank 也一样。请用标签掩码识别忽略位置，不能用零值判断。分块模式下损失只收到当前块，不引入额外的 all-gather。

## Custom Loss

如需自定义 RL loss，建议基于当前的 RL loss 基类实现：

- [`BaseRLLossConfig`](xtuner.v1.rl.loss.BaseRLLossConfig)：负责从训练数据字典构造 loss context。
- [`BaseRLLossKwargs`](xtuner.v1.rl.loss.BaseRLLossKwargs)：保存实际 loss 计算所需的 tensor 和配置。
- [`BaseRLLossContext`](xtuner.v1.rl.loss.BaseRLLossContext)：负责 batch 内全局校准和实际 loss 计算。

### CustomLossKwargs

第一步，定义自定义 loss 实际需要的参数。若仍然使用 RL 训练数据中的 `shifted_labels`、`advantages`、`old_logprobs` 等字段，可以继承 `BaseRLLossKwargs` 并追加自己的字段：

```python
from typing import Any

import torch

from xtuner.v1.rl.loss import BaseRLLossKwargs


class CustomLossKwargs(BaseRLLossKwargs):
    arg1: Any | None = None
```

### CustomLossConfig

第二步，继承 `BaseRLLossConfig`，声明对应的 context 和 kwargs 类型。若自定义字段需要从 `data` 中读取，可以覆盖 `build()`：

```python
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.rl.loss import BaseRLLossConfig


class CustomLossConfig(BaseRLLossConfig):
    arg1: Any

    @property
    def loss_ctx_cls(self) -> type["CustomLossContext"]:
        return CustomLossContext

    @property
    def _loss_kwargs_cls(self) -> type["CustomLossKwargs"]:
        return CustomLossKwargs

    def build(
        self,
        data: dict,
        sp_mesh: DeviceMesh | None = None,
    ) -> "CustomLossContext | None":
        # 从 data 中读取 shifted_labels、advantages、old_logprobs 等字段，
        # 构造 CustomLossKwargs 后返回 CustomLossContext(self, loss_kwargs)。
        ...
```

### CustomLossContext

第三步，继承 `BaseRLLossContext`，实现 `build_batches()` 和 `loss_fn()`：

```python
from typing import Any

import torch

from xtuner.v1.rl.loss import BaseRLLossContext


class CustomLossContext(BaseRLLossContext):
    loss_cfg: CustomLossConfig
    loss_kwargs: CustomLossKwargs

    @staticmethod
    def build_batches(loss_ctx_list: list["CustomLossContext"]) -> list["CustomLossContext"]:
        # 在这里统计当前梯度累积 batch 内的有效 token，
        # 并为每个 loss_ctx.loss_kwargs 写入 loss weight。
        ...

    def loss_fn(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: CustomLossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        # 计算当前 iter 的 loss，并返回 loss 与额外日志信息。
        ...
```

如果自定义算法仍然遵循 GRPO 的数据流，只是替换 policy loss 形式，优先使用 `register_policy_loss()` 注册新的 policy loss 函数，并在 `GRPOLossConfig.policy_loss_cfg["loss_type"]` 中指定它；只有当所需字段、全局校准方式或 loss 组合方式发生变化时，才需要自定义完整的 `LossConfig/LossContext`。
