"""DeepSeek-V4.1 ``DeepseekV41Config`` 与 ``CSA2Config`` attention 字段校验契约测试。

- TestV41CSA2AttentionConfigValidation
  - test_csa2_and_mha_configs_are_accepted CSA2 实例在核心基类与 DeepseekV41Config 上校验通过且可从 dict 恢复，MHA 保持兼容
  - test_deepseek_v41_invalid_attention_forms_are_rejected 非法 attention 输入被 DeepseekV41Config 严格拒绝
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from xtuner.v1.model.core import MoEConfig, TransformerConfig
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def _csa2_config() -> CSA2Config:
    return CSA2Config(
        num_attention_heads=2,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        sliding_window=4,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        compress_ratios=[0, 0],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )


def _base_cases() -> list[tuple[type[Any], dict[str, Any]]]:
    common = {
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "eos_token_id": 2,
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
    }
    moe_extra = {
        "n_routed_experts": 4,
        "n_shared_experts": 0,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "router": GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
    }
    return [
        (TransformerConfig, dict(common)),
        (MoEConfig, {**common, **moe_extra}),
    ]


class TestV41CSA2AttentionConfigValidation:
    """CSA2Config 与 DeepseekV41Config 的 attention 字段 Pydantic 校验公开行为。"""

    def test_csa2_and_mha_configs_are_accepted(self) -> None:
        # 验证 CSA2Config 实例经核心基类与 DeepseekV41Config 校验通过、dict 可恢复为 CSA2Config，MHAConfig 实例兼容
        csa2 = _csa2_config()
        mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention")
        for cls, kwargs in _base_cases():
            assert cls(attention=csa2, **kwargs).attention is csa2
            assert cls(attention=mha, **kwargs).attention is mha
        deepseek = DeepseekV41Config(num_hidden_layers=2, attention=csa2)
        assert deepseek.attention is csa2
        restored = DeepseekV41Config.model_validate({"num_hidden_layers": 2, "attention": csa2.model_dump()})
        assert isinstance(restored.attention, CSA2Config)

    def test_deepseek_v41_invalid_attention_forms_are_rejected(self) -> None:
        # 验证非法 dict、含额外键的 dict 与裸字符串 attention 在 DeepseekV41Config 上同样被拒绝
        mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention")
        for invalid in ({"unexpected": "dict"}, {**mha.model_dump(), "extra_key": 1}, "not-a-config"):
            with pytest.raises(ValidationError):
                DeepseekV41Config(num_hidden_layers=2, attention=invalid)  # type: ignore[arg-type]
