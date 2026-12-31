"""DeepSeek-V4.1 专有优化器参数角色测试（从只读核心测试区 `tests/model/core/` 归入模型家族写区）。

TestDeepseekV41DSparkParamRoles
    test_markov_and_confidence_heads_route_to_lm_head_and_adamw  DSpark 词表头与标量置信投影路由到 embedding/lm_head/adamw 组而非 muon 组
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config, DeepseekV41MTPConfig
from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config


@contextmanager
def _cpu_gloo_pg() -> Iterator[None]:
    # 已有外部初始化进程组时直接复用且不销毁；否则自建 1-rank Gloo 并仅在自建时销毁。
    if dist.is_initialized():
        yield
        return
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("gloo", init_method=f"file://{Path(tmp) / 'pg_init'}", rank=0, world_size=1)
        try:
            yield
        finally:
            dist.destroy_process_group()


class TestDeepseekV41DSparkParamRoles:
    """DeepSeek-V4.1 DSpark 词表头与置信度投影的真实 Muon 参数组行为。"""

    def test_markov_and_confidence_heads_route_to_lm_head_and_adamw(self) -> None:
        # markov embed/head 与 confidence proj 分别归入 embedding/lm_head/adamw 角色，真实 Muon 分组落到对应 LR
        attention = CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            rope_scaling=None,
            compress_ratios=[0, 0, 0],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=-1,
            candidate_topk_blocks=1,
            candidate_block_size=2,
        )
        model = DeepseekV41Config(
            vocab_size=32,
            max_position_embeddings=64,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=16,
            moe_intermediate_size=16,
            rms_norm_eps=1e-20,
            attention=attention,
            n_routed_experts=2,
            n_shared_experts=0,
            num_experts_per_tok=1,
            engram=None,
            dspark=DeepseekV41MTPConfig(
                num_layers=1,
                block_size=5,
                noise_token_id=31,
                target_layer_ids=[0, 1],
                markov_rank=4,
                n_routed_experts=2,
                num_experts_per_tok=2,
                num_anchors=2,
                attn_backend="eager",
                anchor_seed=7,
            ),
            compile_cfg=False,
        ).build()
        assert model.mtp is not None

        # Muon 对 num_experts>1 的专家参数组要求 DTensor：在 1-rank Gloo CPU mesh 上以 Replicate 包装专家模块参数
        # （Replicate 无 Shard 维度，不会触发额外 dist.new_group），真实构造 Muon 后检查公开 param_groups。
        cfg = MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003, adamw_params_lr=0.005, use_triton=False)
        with _cpu_gloo_pg():
            mesh = init_device_mesh("cpu", (1,))
            for module in model.modules():
                if (getattr(module, "num_routed_experts", 0) or 0) > 1:
                    for name, p in list(module.named_parameters(recurse=False)):
                        dt = distribute_tensor(p.detach(), mesh, (Replicate(),))
                        module._parameters[name] = torch.nn.Parameter(dt, requires_grad=p.requires_grad)

            roles = model.collect_optim_param_roles()
            groups = cfg.build(model).param_groups

        stage = cast(Any, model.mtp[-1])
        markov_embed = stage.markov_head.embed.weight
        markov_head = cast(torch.Tensor, stage.markov_head.head.weight)
        confidence_proj = stage.confidence_head.proj.weight
        assert roles["mtp.0.markov_head.embed.weight"] == "embedding"
        assert roles["mtp.0.markov_head.head.weight"] == "lm_head"
        assert roles["mtp.0.confidence_head.proj.weight"] == "adamw"

        def _group_for(param: torch.Tensor) -> dict[str, Any]:
            matched = [g for g in groups if any(p is param for p in g["params"])]
            assert len(matched) == 1
            return matched[0]

        embed_group = _group_for(markov_embed)
        head_group = _group_for(markov_head)
        confidence_group = _group_for(confidence_proj)
        assert embed_group["algorithm"] == "adamw" and embed_group["lr"] == 0.001
        assert head_group["algorithm"] == "adamw" and head_group["lr"] == 0.003
        assert confidence_group["algorithm"] == "adamw" and confidence_group["lr"] == 0.005
