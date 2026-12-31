# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.2 无挂载盘 CPU 配置不可变性与 StackHooks 环境变量缓存行为测试。

- TestGlm52ConfigNonMutation
  - test_validator_normalizes_on_init_and_build_does_not_mutate_caller_config: 构造期归一化物理 MTP indexer_types 且 build() 不篡改调用方 Config
- TestGlm52StackHooksEnvCaching
  - test_before_stack_resolves_offload_env_once_per_forward: before_stack 单次解析 XTUNER_DSA_TOPK_OFFLOAD，逐层 offload_tensors_for_layer 零 os.getenv 调用
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.glm52 import DSAMLAConfig, Glm52DSACarry, Glm52MoEConfig, Glm52StackHooks
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


def _tiny_glm52_config(*, mtp_config: MTPConfig | None = None) -> Glm52MoEConfig:
    return Glm52MoEConfig(
        vocab_size=32,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1],
        num_hidden_layers=3,
        first_k_dense_replace=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        attention=DSAMLAConfig(
            kv_lora_rank=8,
            q_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            head_dim=4,
            num_attention_heads=2,
            index_topk=4,
            index_head_dim=8,
            index_n_heads=2,
            index_topk_freq=2,
            index_skip_topk_offset=1,
            indexer_rope_interleave=True,
            indexer_backend="torch",
        ),
        hf_head_dim=4,
        qk_head_dim=8,
        router=NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            router_scaling_factor=1.0,
        ),
        mtp_config=mtp_config,
        compile_cfg=False,
    )


class TestGlm52ConfigNonMutation:
    """Glm52MoEConfig 构造期 validator 归一化与 build() 零调用方副作用契约。"""

    def test_validator_normalizes_on_init_and_build_does_not_mutate_caller_config(self) -> None:
        # 回归 F10.3：带 mtp_config 构造时 validator 立即补齐物理 MTP indexer_types；
        # 若调用方在构造后才设置 mtp_config 再调用 build()，build() 仅操作内部副本且不篡改调用方 Config。
        init_cfg = _tiny_glm52_config(mtp_config=MTPConfig(num_layers=2, share_weights=True))
        assert init_cfg.attention.indexer_types == ["full", "shared", "full", "full"]

        caller_cfg = _tiny_glm52_config(mtp_config=None)
        assert caller_cfg.attention.indexer_types is None
        caller_cfg.mtp_config = MTPConfig(num_layers=2, share_weights=False)
        before = caller_cfg.model_dump()
        with torch.device("meta"):
            model = caller_cfg.build()

        assert caller_cfg.model_dump() == before
        assert caller_cfg.attention.indexer_types is None
        assert model.config.attention.indexer_types == ["full", "shared", "full", "full", "shared"]

        bad_cfg = _tiny_glm52_config(mtp_config=None)
        bad_cfg.attention.indexer_types = ["full", "full", "full", "shared"]
        bad_cfg.mtp_config = MTPConfig(num_layers=1, share_weights=True)
        with pytest.raises(ValueError, match="physical MTP indexer_types"):
            bad_cfg.build()


class TestGlm52StackHooksEnvCaching:
    """Glm52StackHooks 每步入口单次解析 XTUNER_DSA_TOPK_OFFLOAD 的热路径契约。"""

    def test_before_stack_resolves_offload_env_once_per_forward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 回归 F10.2：before_stack 解析一次 XTUNER_DSA_TOPK_OFFLOAD 并缓存至 after_stack，
        # 层循环内多次调用 offload_tensors_for_layer 零 os.getenv 调用，且步间动态切换仍生效。
        hooks = Glm52StackHooks([0, 0, 2, 2])
        seq_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu")
        topk = torch.tensor([[0], [1]], dtype=torch.int32)
        carry = Glm52DSACarry(dsa_topk_ids=topk)

        monkeypatch.setenv("XTUNER_DSA_TOPK_OFFLOAD", "1")
        hidden, _, _, _ = hooks.before_stack(torch.ones(1, 4, 8), seq_ctx)
        orig_getenv = os.getenv

        def _forbid_offload_getenv(key: str, default=None):
            if key == "XTUNER_DSA_TOPK_OFFLOAD":
                raise AssertionError("offload_tensors_for_layer must not call os.getenv inside stack forward")
            return orig_getenv(key, default)

        with patch("xtuner.v1.model.glm52.glm52.os.getenv", side_effect=_forbid_offload_getenv):
            assert hooks.offload_tensors_for_layer(0, hidden, carry) == []
            assert hooks.offload_tensors_for_layer(1, hidden, carry) == [topk]
            assert hooks.offload_tensors_for_layer(2, hidden, carry) == []
            assert hooks.offload_tensors_for_layer(3, hidden, carry) == [topk]
        hooks.after_stack(hidden, None, carry, None)

        # 步间切换环境变量为 0 后，下一轮 before_stack 立即生效。
        monkeypatch.setenv("XTUNER_DSA_TOPK_OFFLOAD", "0")
        hooks.before_stack(torch.ones(1, 4, 8), seq_ctx)
        with patch("xtuner.v1.model.glm52.glm52.os.getenv", side_effect=_forbid_offload_getenv):
            assert hooks.offload_tensors_for_layer(1, hidden, carry) == []
        hooks.after_stack(hidden, None, carry, None)
