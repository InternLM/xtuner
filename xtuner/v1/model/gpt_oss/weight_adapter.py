"""Model-private HF weight adapter for GPT-OSS interleaved/transposed expert
tensors."""

from dataclasses import dataclass, field

import torch

from xtuner.v1.model.hf import StandardHFWeightAdapter
from xtuner.v1.model.hf.adapter import HFWeightAdapter


__all__ = ["GptOssWeightAdapter"]


@dataclass(frozen=True)
class GptOssWeightAdapter(HFWeightAdapter):
    """Maps post-3B ``mlp.*`` MoEFFN runtime keys and tensors to HF GPT-OSS
    stacked layout."""

    n_routed_experts: int
    tie_word_embeddings: bool = False
    _key_adapter: StandardHFWeightAdapter = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_key_adapter",
            StandardHFWeightAdapter(
                prefix="model.",
                expert_layout="stacked_3d_gate_up_down",
                tie_word_embeddings=self.tie_word_embeddings,
                n_routed_experts=self.n_routed_experts,
                literal_rewrites=((".mlp.gate.", ".mlp.router."),),
            ),
        )

    def to_hf_key_list(self, key: str) -> list[str]:
        return self._key_adapter.to_hf_key_list(key)

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        if "fused_w1w3.weight" in name:
            # hf: [E, H, 2*I]（gate/up 逐元素交错） -> xtuner: [E*2*I, H]（每专家先 gate 后 up）
            num_experts, hidden_size = loaded_tensor.shape[:2]
            loaded_tensor = loaded_tensor.transpose(1, 2)
            loaded_tensor = loaded_tensor.reshape(num_experts, -1, 2, hidden_size)
            loaded_tensor = loaded_tensor.transpose(1, 2).reshape(-1, hidden_size)
        elif "fused_w2.weight" in name:
            # hf: [E, I, H] -> xtuner: [E*H, I]
            loaded_tensor = loaded_tensor.transpose(1, 2).flatten(0, 1)
        if "fused_w1w3.bias" in name:
            # hf: [E, 2*I] 交错 -> xtuner: 1D [E*2*I]（每专家先 gate 后 up，供 Expert TP 切条带）
            num_experts = loaded_tensor.size(0)
            loaded_tensor = loaded_tensor.reshape(num_experts, -1, 2)
            loaded_tensor = loaded_tensor.transpose(1, 2).reshape(-1)
        return loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        if ".experts." not in hf_param_name:
            return safetensor
        num_experts = self.n_routed_experts
        if "gate_up_proj" in hf_param_name and "gate_up_proj_bias" not in hf_param_name:
            # xtuner: [E*2*I, H] -> hf: [E, H, 2*I]
            hidden_size = safetensor.size(1)
            safetensor = safetensor.reshape(num_experts, 2, -1, hidden_size)
            safetensor = safetensor.permute(0, 3, 2, 1).reshape(num_experts, hidden_size, -1)
        elif "down_proj" in hf_param_name and "down_proj_bias" not in hf_param_name:
            # xtuner: [E*H, I] -> hf: [E, I, H]
            expert_dim = safetensor.size(1)
            safetensor = safetensor.reshape(num_experts, -1, expert_dim).transpose(1, 2).contiguous()
        elif "gate_up_proj_bias" in hf_param_name:
            # xtuner: [E*2*I]（每专家先 gate 后 up） -> hf: [E, 2*I] 交错
            safetensor = safetensor.reshape(num_experts, 2, -1).transpose(1, 2).reshape(num_experts, -1)
        return safetensor
