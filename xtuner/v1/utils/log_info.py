from typing import Any

import torch


class ModelForwardExtraLogInfo(dict):
    """An extensible dictionary for carrying extra information in the model's
    output.

    In the Reinforcement Learning (RL) training process, this information will be processed by the `TrainingWorker`.
    In the SFT/Pretraining process, this information will be processed by the `Trainer`.
    """

    # Tensor to store the maximum model params update ratio.
    # Shape: `(n_chunk, intra_layer_micro_batch, 1)` if intra_layer_micro_batch > 1 else `(n_chunk, 1)`
    max_ratio: torch.Tensor
    # Tensor to store the ranking loss for logging.
    # Shape: `(intra_layer_micro_batch, 1)` if intra_layer_micro_batch > 1 else `(1,)`
    local_base_loss: torch.Tensor

    def __init__(self, init_dict: dict[str, Any] | None = None):
        super().__init__()
        if init_dict:
            for k, v in init_dict.items():
                self[k] = v

    def append(self, input_info: dict[str, Any]):
        for key, tensor in input_info.items():
            # 统一处理为 2D 张量后在第 0 维拼接
            if tensor.dim() == 0:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.unsqueeze(0)
            if key in self:
                self[key] = torch.cat([self[key], tensor], dim=0)
            else:
                self[key] = tensor

    @staticmethod
    def _reduce_tensor(value: torch.Tensor, op: str) -> torch.Tensor:
        while value.dim() >= 1:
            if op == "sum":
                value = torch.sum(value, dim=-1)
            elif op == "max":
                value = torch.max(value, dim=-1).values
            elif op == "min":
                value = torch.min(value, dim=-1).values
            else:
                raise ValueError(f"Unsupported reduce op: {op}")
        return value

    def get(self):
        return_dict = {}
        # 当增加新的字段时，需要在这里添加相应的处理逻辑
        sum_keys = (
            "local_base_loss",
            "reduced_train_policy_ratio_abs_dev_sum",
            "reduced_train_policy_clip_low_count",
            "reduced_train_policy_clip_high_count",
            "reduced_train_policy_kl1_sum",
            "reduced_train_policy_kl3_sum",
            "reduced_train_policy_valid_count",
            "reduced_distillation_kl_sum",
            "reduced_distillation_abs_loss_sum",
            "reduced_distillation_valid_count",
            "reduced_tool_audited_tokens",
            "reduced_tool_student_error_tokens",
            "reduced_tool_forbidden_close_positions",
            "reduced_tool_teacher_error_tokens",
            "reduced_opd_reverse_kl_sum",
            "reduced_opd_abs_logprob_loss_sum",
            "reduced_topk_opd_kl_sum",
            "reduced_topk_opd_loss_sum",
            "reduced_topk_opd_student_selected_mass_sum",
            "reduced_topk_opd_teacher_selected_mass_sum",
            "reduced_topk_opd_overlap_fraction_sum",
            "reduced_topk_opd_valid_count",
        )
        max_keys = ("max_ratio", "reduced_train_policy_ratio_max")
        min_keys = ("reduced_train_policy_ratio_min",)
        for keys, op in ((sum_keys, "sum"), (max_keys, "max"), (min_keys, "min")):
            for key in keys:
                if key in self:
                    return_dict[key] = self._reduce_tensor(self[key], op).item()
        return return_dict
