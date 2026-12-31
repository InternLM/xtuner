"""Ref-free 4-class tool protocol loss on the #2448 PackSpec pipeline.

Covered behavior:
- TestRolloutStateAndPackSpecSymmetry
  - test_rollout_state_setstate_clone_reset_and_length_validation
  - test_pack_spec_batch_gated_symmetry_mixed_empty_and_chunk_cat
  - test_cpu_first_sp_split_aligns_proto_and_pre_is_fields
- TestHuberFloorAndConfigGuards
  - test_anti_paravt_and_hyperparameter_range_guards
  - test_huber_floor_three_regimes_analytic_vs_autograd
  - test_huber_floor_skips_non_skeleton_dirty_traj_and_survives_kpop_mask
  - test_audit_mode_keeps_post_is_kl_until_protocol_regularization_enabled
- TestFourClassAdvantageRoutingAndBoundaryBalance
  - test_four_class_pg_advantage_routing
  - test_controller_group_boundary_zero_sum_balance_and_dp_sp_parity
- TestRefFreeObservabilityAndRolloutIsMerge
  - test_j19_actor_keeps_has_ref_false_and_reduces_proto_stats_across_dp_sp
  - test_proto_policy_stats_standalone_and_base_loss_defaults
  - test_controller_rollout_protocol_scalars_coexist_with_glm
  - test_merge_rollout_is_metrics_empty_and_post_mask_valid
- TestEndToEndSessionServerToTrainStep
  - test_e2e_session_server_export_gate_train_step
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import aiohttp
import pytest
import ray
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pydantic import ValidationError
from session_server.harness import (
    FakeBackend,
    FakeRayBoundary,
    LocalRayStoreProxy,
    _find_free_port,
    make_tokenizer_dir,
)
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto.rl_data import RolloutState, Status, discard_rollout_state
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.advantage import GRPOAdvantageConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import GRPOLossConfig, GRPOLossContext, OrealLossConfig
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling, merge_rollout_is_metrics
from xtuner.v1.rl.tool_protocol import ProtocolTokenClass
from xtuner.v1.rl.trainer.actor_worker import ActorSnapshot, ActorWorker
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.proto_policy_stats import ProtoPolicyStats
from xtuner.v1.rl.trainer.role_worker import RoleContext
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.rl.utils import gather_logprobs
from xtuner.v1.train.rl_trainer import BaseRLTrainer, ProduceBatchResult


POLICY_CFG = {"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2}
CONTENT = int(ProtocolTokenClass.CONTENT)
VALID_PROTO = int(ProtocolTokenClass.VALID_PROTO)
MALFORMED_PROTO = int(ProtocolTokenClass.MALFORMED_PROTO)
VALID_BOUNDARY = int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)


def _j19_loss_cfg(**overrides) -> GRPOLossConfig:
    params: dict = {
        "policy_loss_cfg": dict(POLICY_CFG),
        "use_kl_loss": False,
        "kl_pre_is_mask": True,
        "proto_skeleton_pg_scale": 0.0,
        "proto_floor_coef": 0.20,
        "proto_floor_logprob": -0.01,
        "proto_floor_delta": 0.05,
        "forbid_malformed_proto_pos_adv": True,
        "balance_proto_boundary_adv": True,
    }
    params.update(overrides)
    return GRPOLossConfig(**params)


def _make_state(
    *,
    rollout_id: int = 1,
    group_id: int = 1,
    session_id: int | None = None,
    prompt_ids: list[int] | None = None,
    response_ids: list[int] | None = None,
    labels: list[int] | None = None,
    logprobs: list[float] | None = None,
    reward_score: float = 1.0,
    proto_token_class: list[int] | None = None,
    proto_is_clean_traj: bool = True,
    proto_boundary_adv_scale: float = 1.0,
    extra_fields: dict | None = None,
) -> RolloutState:
    prompt = [1, 2] if prompt_ids is None else list(prompt_ids)
    response = [3, 4, 5, 6] if response_ids is None else list(response_ids)
    input_ids = prompt + response
    full_labels = ([-100] * len(prompt) + response) if labels is None else list(labels)
    state = RolloutState(
        rollout_id=rollout_id,
        group_id=group_id,
        session_id=session_id,
        message=[],
        prompt_ids=prompt,
        response_ids=response,
        response_model_steps=[0] * len(response),
        reward={"score": reward_score},
        status=Status.COMPLETED,
        proto_token_class=proto_token_class,
        proto_is_clean_traj=proto_is_clean_traj,
        proto_boundary_adv_scale=proto_boundary_adv_scale,
        extra_fields=dict(extra_fields or {}),
    )
    state.set_training_fields(input_ids=input_ids, labels=full_labels, logprobs=logprobs)
    return state


def _make_batch(
    states: list[RolloutState],
    *,
    pack_max_length: int = 12,
    pack_loss_keys: list[str] | None = None,
    steps: tuple[tuple[tuple[int, ...], ...], ...] | None = None,
    trial_supervised_tokens: list[int] | None = None,
    global_indices: tuple[int, ...] | None = None,
) -> TrainBatch:
    indices = tuple(range(len(states))) if global_indices is None else global_indices
    plan_steps = ((tuple(range(len(states))),),) if steps is None else steps
    attrs: dict = {
        "rollout_idx": 1,
        "use_3d_position_ids": False,
        "pack_loss_keys": [] if pack_loss_keys is None else list(pack_loss_keys),
        "has_routed_experts": False,
    }
    if trial_supervised_tokens is not None:
        attrs["trial_supervised_tokens"] = trial_supervised_tokens
    return TrainBatch(
        states,
        RankPlan(global_indices=indices, steps=plan_steps),
        attrs,  # type: ignore[arg-type]
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


def _sp_split_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        sp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("sp",))["sp"]
        # 奇数长度 T=5 经 SP=2 切分后补齐到 6：rank0=[0,1,2]，rank1=[3,4,PAD]；同时测试非默认 ignore_idx=-99。
        cfg = _j19_loss_cfg(ignore_idx=-99)
        data = {
            "shifted_labels": torch.tensor([[-99, 10, 11, 12, 13]], dtype=torch.long),
            "advantages": torch.tensor([[0.0, 1.0, -1.0, 0.5, -0.5]], dtype=torch.float32),
            "proto_token_class": torch.tensor(
                [[CONTENT, VALID_PROTO, MALFORMED_PROTO, VALID_BOUNDARY, VALID_PROTO]], dtype=torch.int8
            ),
            "proto_clean_mask": torch.tensor([[True, True, False, True, True]], dtype=torch.bool),
            "proto_boundary_adv_scale": torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.25]], dtype=torch.float32),
        }
        ctx = cfg.build(data, sp_mesh=sp_mesh, device="cpu")
        assert ctx is not None
        kw = ctx.loss_kwargs
        assert kw.proto_token_class is not None
        assert kw.proto_clean_mask is not None
        assert kw.proto_boundary_adv_scale is not None
        assert kw.pre_is_valid_mask is not None
        assert kw.pre_is_shifted_labels is not None

        assert kw.proto_token_class.dtype == torch.int8
        assert kw.proto_clean_mask.dtype == torch.bool
        assert kw.proto_boundary_adv_scale.dtype == torch.float32
        assert kw.pre_is_valid_mask.dtype == torch.bool
        assert kw.pre_is_shifted_labels.dtype == torch.long

        if rank == 0:
            assert kw.proto_token_class.tolist() == [[CONTENT, VALID_PROTO, MALFORMED_PROTO]]
            assert kw.proto_clean_mask.tolist() == [[True, True, False]]
            torch.testing.assert_close(kw.proto_boundary_adv_scale, torch.tensor([[0.25, 0.25, 0.25]]))
            assert kw.pre_is_valid_mask.tolist() == [[False, True, True]]
            assert kw.pre_is_shifted_labels.tolist() == [[-99, 10, 11]]
        else:
            # SP 尾部 pad 位（索引 2）严格填中性值 0 / False / 1.0 / False / ignore_idx。
            assert kw.proto_token_class.tolist() == [[VALID_BOUNDARY, VALID_PROTO, 0]]
            assert kw.proto_clean_mask.tolist() == [[True, True, False]]
            torch.testing.assert_close(kw.proto_boundary_adv_scale, torch.tensor([[0.25, 0.25, 1.0]]))
            assert kw.pre_is_valid_mask.tolist() == [[True, True, False]]
            assert kw.pre_is_shifted_labels.tolist() == [[12, 13, -99]]
    finally:
        dist.destroy_process_group()


class _DeterministicActorEngine:
    """Deterministic CPU engine whose forward_only emits token-indexed logprobs."""

    def __init__(self, token_logprob_table: torch.Tensor) -> None:
        self.token_logprob_table = token_logprob_table
        self.vocab_size = token_logprob_table.numel()
        self.model = SimpleNamespace(compile_cfg=None)
        self.head = torch.nn.Linear(self.vocab_size, self.vocab_size, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(self.vocab_size))
        self.forward_only_calls = 0
        self.train_step_calls = 0

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self) -> None:
        pass

    def forward_only(self, *, seq_ctx, loss_ctx):
        self.forward_only_calls += 1
        labels = loss_ctx.loss_kwargs.shifted_labels
        safe_ids = labels.clamp(min=0, max=self.vocab_size - 1)
        out = self.token_logprob_table[safe_ids]
        return {"loss": out.masked_fill(labels.eq(-100), 0.0)}

    def train_step(self, *, data_batches):
        self.train_step_calls += 1
        total = 0.0
        extra_info = None
        for item in data_batches:
            ctx = item["loss_ctx"]["lm"]
            seq_len = ctx.loss_kwargs.shifted_labels.size(1)
            hidden = torch.zeros(1, seq_len, self.vocab_size, requires_grad=True)
            loss, (_, extra_info) = ctx.forward(hidden, self.head.weight)
            loss.backward()
            total += float(loss.detach())
        return {"total_loss": total, "logs_info": {}, "extra_info": extra_info}

    def clip_grad_norm(self) -> torch.Tensor:
        return torch.tensor(1.0)

    def step_optimizer(self, grad_norm) -> bool:
        return True


def _build_test_actor_worker(
    loss_cfg: GRPOLossConfig,
    *,
    engine: Any,
    data_mesh: Any,
    rank: int = 0,
    logger_name: str = "test_actor_worker",
    pack_max_length: int = 16,
    ref_model: Any = None,
) -> tuple[ActorWorker, SimpleNamespace, MagicMock]:
    """通过真实 ActorWorker.__init__ 构造测试实例，仅在外部边界替换 TrainEngine / WeightUpdater / Ref 模型构建。"""
    worker_cfg = SimpleNamespace(
        optimizer_steps=1,
        pack_strategy="lpt",
        pack_seed=0,
        pack_extra_buffer_size=0,
        pack_max_length=pack_max_length,
        loss_cfg=loss_cfg,
        model_cfg=Qwen3Dense0P6BConfig(),
        optim_cfg=MagicMock(),
        fsdp_cfg=MagicMock(),
        lr_cfg=MagicMock(),
        load_from=None,
        ref_load_from=None,
        ref_model_fsdp_cfg=None,
        scheduler_steps=None,
        train_teacher_manager_config=None,
        profile_step=None,
        profile_time=False,
        profile_memory=False,
        sft_dataloader_cfg=None,
        sft_global_batch_size=0,
        sft_loss_cfg=None,
        rollout_steps_per_sft=100,
        seed=0,
        distillation_config=None,
    )
    role_ctx = RoleContext(
        data_mesh=data_mesh,
        device=torch.device("cpu"),
        rank=rank,
        seed=0,
        logger=logging.getLogger(logger_name),
        log_dir=None,
    )
    with (
        patch("xtuner.v1.rl.trainer.actor_worker.TrainEngine", return_value=engine),
        patch(
            "xtuner.v1.rl.trainer.actor_worker.build_frozen_model",
            return_value=ref_model if ref_model is not None else MagicMock(),
        ) as mock_build_ref,
        patch("xtuner.v1.rl.trainer.actor_worker.WeightUpdater"),
    ):
        worker = ActorWorker(worker_cfg, role_ctx)  # type: ignore[arg-type]
    return worker, worker_cfg, mock_build_ref


def _dp_sp_proto_stats_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        dp_rank = mesh["dp"].get_local_rank()

        # 构造跨 DP=2 × SP=2 的 3 条样本（含奇数长度、空调度 pack ()、KPop 掩码、脏轨排除与边界配平）。
        # 词表 token id -> old_logprob 固定查表，方便与解析真值逐项比对。
        lp_table = torch.tensor(
            [
                -0.20,  # 0 (pad)
                -0.20,  # 1 (prompt)
                -0.005,  # 2: VALID_PROTO healthy (> -0.01)
                -0.04,  # 3: VALID_PROTO quadratic deficit = 0.03 (KPop 保留)
                -0.20,  # 4: VALID_PROTO linear deficit = 0.19 (KPop 丢弃: rollout_lp = -3.0)
                -0.30,  # 5: MALFORMED_PROTO (KPop 保留)
                -0.40,  # 6: MALFORMED_PROTO (KPop 丢弃: rollout_lp = -3.0)
                -0.10,  # 7: VALID_PROTO_BOUNDARY
                -0.15,  # 8: VALID_PROTO_BOUNDARY
                -0.50,  # 9: CONTENT
            ],
            dtype=torch.float32,
        )
        # Sample 0 (DP 0, clean pos, adv=+2.0, bnd_scale=0.5):
        #   shifted labels: [2(VP healthy), 3(VP quad), 4(VP lin, KPop drop), 7(BND)]
        s0 = _make_state(
            rollout_id=0,
            group_id=1,
            prompt_ids=[1],
            response_ids=[2, 3, 4, 7],
            logprobs=[0.0, -0.005, -0.04, -3.0, -0.10],
            proto_token_class=[CONTENT, VALID_PROTO, VALID_PROTO, VALID_PROTO, VALID_BOUNDARY],
            proto_is_clean_traj=True,
            proto_boundary_adv_scale=0.5,
        )
        # Sample 1 (DP 0, dirty neg, adv=-1.0, bnd_scale=1.0):
        #   shifted labels: [3(VP dirty -> excluded from floor), 5(MAL keep), 6(MAL KPop drop)]
        s1 = _make_state(
            rollout_id=1,
            group_id=1,
            prompt_ids=[1],
            response_ids=[3, 5, 6],
            logprobs=[0.0, -0.04, -0.30, -3.0],
            proto_token_class=[CONTENT, VALID_PROTO, MALFORMED_PROTO, MALFORMED_PROTO],
            proto_is_clean_traj=False,
            proto_boundary_adv_scale=1.0,
        )
        # Sample 2 (DP 1, clean neg, adv=-1.0, bnd_scale=1.0, 奇数长度 T=3 触发 SP=2 补齐):
        #   shifted labels: [9(CONTENT), 8(BND), 2(VP healthy)]
        s2 = _make_state(
            rollout_id=2,
            group_id=1,
            prompt_ids=[1],
            response_ids=[9, 8, 2],
            logprobs=[0.0, -0.50, -0.15, -0.005],
            proto_token_class=[CONTENT, CONTENT, VALID_BOUNDARY, VALID_PROTO],
            proto_is_clean_traj=True,
            proto_boundary_adv_scale=1.0,
        )

        # 解析真值（跨 3 条样本合计，不受 SP=2 重复累加或 DP=2 遗漏影响）：
        # VALID_PROTO 位置共 5 个: s0:[2(-0.005), 3(-0.04), 4(-0.20)], s1:[3(-0.04)], s2:[2(-0.005)]
        expected_vp_skel_mlp = (-0.005 - 0.04 - 0.20 - 0.04 - 0.005) / 5.0
        expected_vp_min_lp = -0.20
        # KPop mask_threshold=(2.0, 0.5): exp(-0.20 - (-3.0)) = exp(2.8) > 2.0 -> s0[4] & s1[6] 被丢弃
        expected_kpop_drop_vp = 1.0 / 5.0
        expected_kpop_drop_mal = 1.0 / 2.0
        # VALID_PROTO_BOUNDARY 共 2 个: s0[7](-0.10, adv=+2.0, scale=0.5), s2[8](-0.15, adv=-1.0, scale=1.0)
        expected_vp_bnd_mlp = (-0.10 - 0.15) / 2.0
        expected_vp_bnd_raw_adv = 2.0 + (-1.0)
        expected_vp_bnd_pg_adv = 2.0 * 0.5 + (-1.0) * 1.0  # 精确归零!
        # Floor mask (clean VALID_PROTO & pre-IS): s0:[2, 3, 4] + s2:[2] = 4 个；其中 < -0.01 有 s0[3], s0[4] = 2 个
        expected_floor_active_ratio = 2.0 / 4.0
        tau, delta, coef = -0.01, 0.05, 0.20
        d3 = tau - (-0.04)  # 0.03 <= 0.05 -> 0.5 * 0.03^2 / 0.05 = 0.009
        h3 = 0.5 * d3 * d3 / delta
        d4 = tau - (-0.20)  # 0.19 > 0.05 -> 0.19 - 0.025 = 0.165
        h4 = d4 - 0.5 * delta
        # Post-IS 有效 token 总数: s0(3) + s1(2) + s2(3) = 8
        expected_floor_loss_token = (h3 + h4) * coef / 8.0
        # Sample 归约: s0 trial_len=4 (w=1/4), s1 trial_len=3 (w=1/3), s2 trial_len=3 (w=1/3); 3 条 Trial -> denom=3.0
        expected_floor_loss_sample = ((h3 + h4) * (1.0 / 4.0)) * coef / 3.0

        for loss_reduction, expected_floor_loss in (
            ("token", expected_floor_loss_token),
            ("sample", expected_floor_loss_sample),
        ):
            loss_cfg = _j19_loss_cfg(
                loss_reduction=loss_reduction,
                rollout_is=RolloutImportanceSampling(
                    rollout_is_mode="mask",
                    rollout_is_threshold=(2.0, 0.5),
                    rollout_is_mask_threshold=(2.0, 0.5),
                ),
            )
            engine = _DeterministicActorEngine(lp_table)
            worker, _, _ = _build_test_actor_worker(
                loss_cfg,
                engine=engine,
                data_mesh=mesh,
                rank=rank,
                logger_name=f"test_dp_sp_proto_{rank}",
                pack_max_length=8,
            )

            pack_keys = [
                "rollout_logprobs",
                "proto_token_class",
                "proto_clean_mask",
                "proto_boundary_adv_scale",
            ]
            trial_totals = [4, 3, 3] if loss_reduction == "sample" else None
            if dp_rank == 0:
                # DP 0 带真实 pack (0, 1) 与空调度 pack ()，验证空 pack 零污染。
                batch = _make_batch(
                    [s0, s1],
                    pack_max_length=7,
                    pack_loss_keys=pack_keys,
                    steps=(((0, 1), ()),),
                    global_indices=(0, 1),
                    trial_supervised_tokens=trial_totals,
                )
                batch.set_advantages([2.0, -1.0])
            else:
                # DP 1 带奇数长度单样本 pack (0,) 与空调度 pack ()。
                batch = _make_batch(
                    [s2],
                    pack_max_length=3,
                    pack_loss_keys=pack_keys,
                    steps=(((0,), ()),),
                    global_indices=(2,),
                    trial_supervised_tokens=trial_totals,
                )
                batch.set_advantages([-1.0])

            with (
                patch(
                    "xtuner.v1.rl.trainer.role_worker.DEVICE_MODULE",
                    SimpleNamespace(reset_peak_memory_stats=lambda: None),
                ),
                patch("xtuner.v1.rl.trainer.role_worker.DEVICE", "cpu"),
                patch("xtuner.v1.rl.trainer.role_worker.get_device_memory_stats", return_value={}),
            ):
                log_item = worker.fit(batch)

            assert "tool_protocol_metrics" in log_item
            proto_metrics = log_item["tool_protocol_metrics"]
            expected_keys = {
                "tool_protocol/vp_skeleton_mlp",
                "tool_protocol/valid_proto_min_logprob",
                "tool_protocol/vp_boundary_mlp",
                "tool_protocol/vp_boundary_raw_net_adv_sum",
                "tool_protocol/vp_boundary_pg_net_adv_sum",
                "tool_protocol/vp_skeleton_floor_active_ratio",
                "tool_protocol/vp_skeleton_floor_loss",
                "tool_protocol/kpop_dropped_ratio_valid_proto",
                "tool_protocol/kpop_dropped_ratio_malformed_proto",
            }
            assert set(proto_metrics.keys()) == expected_keys
            assert proto_metrics["tool_protocol/vp_skeleton_mlp"] == pytest.approx(expected_vp_skel_mlp, abs=1e-6)
            assert proto_metrics["tool_protocol/valid_proto_min_logprob"] == pytest.approx(
                expected_vp_min_lp, abs=1e-6
            )
            assert proto_metrics["tool_protocol/vp_boundary_mlp"] == pytest.approx(expected_vp_bnd_mlp, abs=1e-6)
            assert proto_metrics["tool_protocol/vp_boundary_raw_net_adv_sum"] == pytest.approx(
                expected_vp_bnd_raw_adv, abs=1e-6
            )
            assert proto_metrics["tool_protocol/vp_boundary_pg_net_adv_sum"] == pytest.approx(
                expected_vp_bnd_pg_adv, abs=1e-6
            )
            assert proto_metrics["tool_protocol/vp_skeleton_floor_active_ratio"] == pytest.approx(
                expected_floor_active_ratio, abs=1e-6
            )
            assert proto_metrics["tool_protocol/vp_skeleton_floor_loss"] == pytest.approx(
                expected_floor_loss, abs=1e-6
            )
            assert proto_metrics["tool_protocol/kpop_dropped_ratio_valid_proto"] == pytest.approx(
                expected_kpop_drop_vp, abs=1e-6
            )
            assert proto_metrics["tool_protocol/kpop_dropped_ratio_malformed_proto"] == pytest.approx(
                expected_kpop_drop_mal, abs=1e-6
            )

            # 无协议数据时不应写入 tool_protocol_metrics。
            plain_s = _make_state(rollout_id=10 + dp_rank, group_id=2, prompt_ids=[1], response_ids=[9, 9])
            plain_cfg = GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG))
            worker.loss_cfg = plain_cfg
            worker.config.loss_cfg = plain_cfg
            plain_batch = _make_batch(
                [plain_s],
                pack_max_length=4,
                pack_loss_keys=[],
                steps=(((0,),),),
                global_indices=(0,),
            )
            plain_batch.set_advantages([0.0])
            with (
                patch(
                    "xtuner.v1.rl.trainer.role_worker.DEVICE_MODULE",
                    SimpleNamespace(reset_peak_memory_stats=lambda: None),
                ),
                patch("xtuner.v1.rl.trainer.role_worker.DEVICE", "cpu"),
                patch("xtuner.v1.rl.trainer.role_worker.get_device_memory_stats", return_value={}),
            ):
                plain_log = worker.fit(plain_batch)
            assert "tool_protocol_metrics" not in plain_log
    finally:
        dist.destroy_process_group()


class TestRolloutStateAndPackSpecSymmetry:
    """#2448 RolloutState 生命周期与 TrainBatch / PackSpec 对称契约。"""

    def test_rollout_state_setstate_clone_reset_and_length_validation(self) -> None:
        # 旧 pickle 缺省 3 个协议字段经 __setstate__ 安全回填；clone/reset/discard 复位；长度失配立即报错。
        # 示例:
        #   len(labels)=6, len(proto_token_class)=3 -> validate_training() & TrainBatch 均抛 ValueError
        #   apply_response_mask 屏蔽 MALFORMED 位后，TrainBatch 仍识为脏轨(clean=False)且屏蔽位类别清 0
        state = _make_state(
            proto_token_class=[CONTENT, CONTENT, VALID_PROTO, MALFORMED_PROTO, VALID_BOUNDARY, CONTENT],
            proto_is_clean_traj=False,
            proto_boundary_adv_scale=0.4,
        )
        state.validate_training()

        # 模拟历史 replay_buffer.pth：剥离 3 个新增字段后经 __setstate__ 恢复默认值。
        legacy_state = state.__getstate__()
        for key in ("proto_token_class", "proto_boundary_adv_scale", "proto_is_clean_traj"):
            legacy_state["__dict__"].pop(key, None)
        restored = RolloutState.__new__(RolloutState)
        restored.__setstate__(legacy_state)
        assert restored.proto_token_class is None
        assert restored.proto_boundary_adv_scale == 1.0
        assert restored.proto_is_clean_traj is True

        # clone_for_attempt / reset_response / discard_rollout_state 均显式复位 3 字段。
        cloned = state.clone_for_attempt(group_id=2, rollout_id=9, session_id=99)
        assert cloned.proto_token_class is None
        assert cloned.proto_boundary_adv_scale == 1.0
        assert cloned.proto_is_clean_traj is True

        to_reset = state.model_copy(deep=True)
        to_reset.reset_response()
        assert to_reset.proto_token_class is None
        assert to_reset.proto_boundary_adv_scale == 1.0
        assert to_reset.proto_is_clean_traj is True

        to_discard = state.model_copy(deep=True)
        discard_rollout_state(to_discard)
        assert to_discard.proto_token_class is None
        assert to_discard.proto_boundary_adv_scale == 1.0
        assert to_discard.proto_is_clean_traj is True

        # apply_response_mask 将 MALFORMED 位 labels 置 -100 后，TrainBatch 仍保留脏轨证据并将该位类别清 0。
        masked_state = _make_state(
            proto_token_class=[CONTENT, CONTENT, VALID_PROTO, MALFORMED_PROTO, VALID_BOUNDARY, CONTENT],
            proto_is_clean_traj=True,
        )
        masked_state.apply_response_mask([True, False, True, True])
        masked_batch = _make_batch(
            [masked_state],
            pack_max_length=5,
            pack_loss_keys=["proto_token_class", "proto_clean_mask"],
        )
        pack = masked_batch.pack(
            (0,), PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu")
        )
        assert pack.loss_fields["proto_token_class"] is not None
        assert pack.loss_fields["proto_clean_mask"] is not None
        assert pack.loss_fields["proto_token_class"].tolist() == [
            [CONTENT, VALID_PROTO, CONTENT, VALID_BOUNDARY, CONTENT]
        ]
        assert pack.loss_fields["proto_clean_mask"].tolist() == [[False, False, False, False, False]]

        # proto_token_class 长度失配在 validate_training 与 TrainBatch 入口均立即 fail-fast。
        bad = _make_state(proto_token_class=[CONTENT, VALID_PROTO, CONTENT])
        with pytest.raises(ValueError, match="proto_token_class length"):
            bad.validate_training()
        with pytest.raises(ValueError, match="proto_token_class length"):
            _make_batch([bad], pack_loss_keys=["proto_token_class"])

    def test_pack_spec_batch_gated_symmetry_mixed_empty_and_chunk_cat(self) -> None:
        # 混合样本 pack 与空调度 pack () 在各类 PackSpec 下键集/dtype/中性值/尾部 padding 严格对称，且 chunk+cat 可反传。
        # 示例:
        #   sample 0 (dirty proto, scale=0.5) + sample 1 (plain None) + pad(2)
        #   proto_clean_mask: [False*4, True*3, False*2]；empty pack: [False*9]
        #   Critic PackSpec(loss_keys=()): 零协议键分配
        s_proto = _make_state(
            rollout_id=0,
            prompt_ids=[1],
            response_ids=[2, 3, 4, 5],
            logprobs=[0.0, -0.1, -0.2, -0.3, -0.4],
            proto_token_class=[CONTENT, VALID_PROTO, MALFORMED_PROTO, VALID_BOUNDARY, CONTENT],
            proto_is_clean_traj=True,  # 含 MALFORMED_PROTO 自动判脏
            proto_boundary_adv_scale=0.5,
        )
        s_plain = _make_state(
            rollout_id=1,
            prompt_ids=[1],
            response_ids=[6, 7, 8],
            logprobs=[0.0, -0.1, -0.2, -0.3],
            proto_token_class=None,
            proto_is_clean_traj=True,
            proto_boundary_adv_scale=1.0,
        )
        proto_keys = ["rollout_logprobs", "proto_token_class", "proto_clean_mask", "proto_boundary_adv_scale"]
        batch = _make_batch([s_proto, s_plain], pack_max_length=9, pack_loss_keys=proto_keys)
        batch.set_advantages([1.0, -1.0])

        # 1) Critic/Teacher 默认 loss_keys=()：真实与空 pack 均只产标准 5 键，零协议键分配。
        spec_empty_keys = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=(), device="cpu")
        real_critic, empty_critic = list(batch.iter_packs([(0, 1), ()], spec_empty_keys))
        for pack in (real_critic, empty_critic):
            assert set(pack.loss_fields.keys()) == {
                "shifted_labels",
                "advantages",
                "rollout_logprobs",
                "returns",
                "old_values",
            }

        # 2) loss_keys=None 与显式请求 3 个协议键：真实与空 pack 键集/dtype/值/padding 严格对称。
        explicit = (
            "advantages",
            "rollout_logprobs",
            "proto_token_class",
            "proto_clean_mask",
            "proto_boundary_adv_scale",
        )
        for loss_keys in (None, explicit):
            spec = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=loss_keys, device="cpu")
            real_pack, empty_pack = list(batch.iter_packs([(0, 1), ()], spec))
            assert set(real_pack.loss_fields.keys()) == set(empty_pack.loss_fields.keys())

            assert real_pack.loss_fields["proto_token_class"] is not None
            assert real_pack.loss_fields["proto_clean_mask"] is not None
            assert real_pack.loss_fields["proto_boundary_adv_scale"] is not None
            assert real_pack.loss_fields["proto_token_class"].dtype == torch.int8
            assert real_pack.loss_fields["proto_clean_mask"].dtype == torch.bool
            assert real_pack.loss_fields["proto_boundary_adv_scale"].dtype == torch.float32
            assert real_pack.loss_fields["proto_token_class"].tolist() == [
                [VALID_PROTO, MALFORMED_PROTO, VALID_BOUNDARY, CONTENT, 0, 0, 0, 0, 0]
            ]
            assert real_pack.loss_fields["proto_clean_mask"].tolist() == [
                [False, False, False, False, True, True, True, False, False]
            ]
            torch.testing.assert_close(
                real_pack.loss_fields["proto_boundary_adv_scale"],
                torch.tensor([[0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]]),
            )

            assert empty_pack.loss_fields["proto_token_class"] is not None
            assert empty_pack.loss_fields["proto_clean_mask"] is not None
            assert empty_pack.loss_fields["proto_boundary_adv_scale"] is not None
            assert empty_pack.loss_fields["proto_token_class"].dtype == torch.int8
            assert empty_pack.loss_fields["proto_clean_mask"].dtype == torch.bool
            assert empty_pack.loss_fields["proto_boundary_adv_scale"].dtype == torch.float32
            assert empty_pack.loss_fields["proto_token_class"].eq(0).all()
            assert empty_pack.loss_fields["proto_clean_mask"].eq(False).all()
            torch.testing.assert_close(empty_pack.loss_fields["proto_boundary_adv_scale"], torch.ones((1, 9)))

        # 3) 未启用协议的 batch：显式点名请求写 None，loss_keys=None 不写入，两种场景真实与空 pack 均对称。
        plain_batch = _make_batch([s_plain], pack_max_length=5, pack_loss_keys=[])
        plain_batch.set_advantages([1.0])
        spec_req = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("proto_token_class", "proto_clean_mask", "proto_boundary_adv_scale"),
            device="cpu",
        )
        real_req, empty_req = list(plain_batch.iter_packs([(0,), ()], spec_req))
        assert set(real_req.loss_fields.keys()) == set(empty_req.loss_fields.keys())
        for key in ("proto_token_class", "proto_clean_mask", "proto_boundary_adv_scale"):
            assert real_req.loss_fields[key] is None
            assert empty_req.loss_fields[key] is None

        spec_all = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu")
        real_all, empty_all = list(plain_batch.iter_packs([(0,), ()], spec_all))
        assert set(real_all.loss_fields.keys()) == set(empty_all.loss_fields.keys())
        for key in ("proto_token_class", "proto_clean_mask", "proto_boundary_adv_scale"):
            assert key not in real_all.loss_fields

        # 4) GRPOLossContext.cat + mode="chunk" 真实前反向验证。
        cfg = _j19_loss_cfg(mode="chunk", chunk_size=3)
        spec_full = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=explicit, device="cpu")
        real_p, empty_p = list(batch.iter_packs([(0, 1), ()], spec_full))
        ctxs: list[GRPOLossContext] = []
        for p in (real_p, empty_p):
            ctx = cast(GRPOLossContext, cfg.build(p.loss_fields, like=p.seq_ctx))
            assert ctx is not None
            old_lp = torch.full_like(ctx.loss_kwargs.shifted_labels, -0.5, dtype=torch.float32)
            ctx.bind_actor_snapshot(ActorSnapshot(ctx.loss_kwargs.shifted_labels, old_lp, None, None))
            ctxs.append(ctx)
        merged = GRPOLossContext.cat(ctxs)
        GRPOLossContext.build_batches([merged])
        torch.manual_seed(0)
        head = torch.nn.Linear(6, 12, bias=False)
        hidden = torch.randn(1, 18, 6, requires_grad=True)
        loss, _ = merged.forward(hidden, head.weight)
        loss.backward()
        assert torch.isfinite(loss)
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum().item() > 0.0

    def test_cpu_first_sp_split_aligns_proto_and_pre_is_fields(self, tmp_path) -> None:
        # 无协议 GRPO+KL 默认不物化 pre_is_*（零开销）；有协议时先在 CPU 按 SP=2 切分对齐 5 个新张量。
        plain_cfg = GRPOLossConfig(
            policy_loss_cfg=dict(POLICY_CFG),
            use_kl_loss=True,
            kl_loss_coef=0.01,
            kl_loss_type="k2",
        )
        plain_data = {
            "shifted_labels": torch.tensor([[-100, 1, 2]], dtype=torch.long),
            "advantages": torch.tensor([[0.0, 1.0, -1.0]], dtype=torch.float32),
        }
        plain_ctx = plain_cfg.build(plain_data, device="cpu")
        assert plain_ctx is not None
        assert plain_ctx.loss_kwargs.pre_is_valid_mask is None
        assert plain_ctx.loss_kwargs.pre_is_shifted_labels is None

        # 显式 kl_pre_is_mask=False 但带 proto_token_class 时，仍构建 pre_is_* 供 Stage 1 KPop 统计。
        kl_off_cfg = _j19_loss_cfg(kl_pre_is_mask=False)
        proto_ctx = kl_off_cfg.build(
            {**plain_data, "proto_token_class": torch.tensor([[0, VALID_PROTO, CONTENT]], dtype=torch.int8)},
            device="cpu",
        )
        assert proto_ctx is not None
        assert proto_ctx.loss_kwargs.pre_is_valid_mask is not None
        assert proto_ctx.loss_kwargs.pre_is_shifted_labels is not None

        mp.spawn(_sp_split_worker, args=((tmp_path / "sp_store").as_uri(),), nprocs=2)


class TestHuberFloorAndConfigGuards:
    """单侧光滑 Huber 概率下界与反 ParaVT 护栏。"""

    def test_anti_paravt_and_hyperparameter_range_guards(self) -> None:
        # 禁止无锚点地削弱骨架 PG（反 ParaVT），拒绝越界超参与已裁撤旧字段，合法配置放行。
        with pytest.raises(ValueError, match="proto_floor_coef"):
            GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG), proto_skeleton_pg_scale=0.0)
        with pytest.raises(ValueError, match="proto_floor_coef"):
            GRPOLossConfig(
                policy_loss_cfg=dict(POLICY_CFG),
                use_kl_loss=True,
                kl_loss_coef=0.0,
                kl_loss_type="k2",
                proto_skeleton_pg_scale=0.5,
            )
        bad_configs: tuple[dict[str, Any], ...] = (
            {"proto_skeleton_pg_scale": -0.1, "proto_floor_coef": 0.1},
            {"proto_skeleton_pg_scale": 1.1, "proto_floor_coef": 0.1},
            {"proto_floor_coef": -0.01},
            {"proto_floor_logprob": 0.0},
            {"proto_floor_logprob": 0.05},
            {"proto_floor_delta": 0.0},
            {"proto_floor_delta": -0.05},
        )
        for bad_kwargs in bad_configs:
            with pytest.raises(ValueError):
                GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG), **bad_kwargs)

        # 未知/已裁撤旧配置项受 extra="forbid" 门禁严格拦截，同时仅允许白名单内的协议字段。
        for bad_extra in ("legacy_proto_ce_weight", "legacy_protect_neg_adv", "legacy_kl_proto_weight"):
            extra_kwargs: dict[str, Any] = {bad_extra: 0.1}
            with pytest.raises(ValidationError):
                GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG), **extra_kwargs)
        assert {
            "kl_pre_is_mask",
            "proto_skeleton_pg_scale",
            "proto_floor_coef",
            "proto_floor_logprob",
            "proto_floor_delta",
            "forbid_malformed_proto_pos_adv",
            "balance_proto_boundary_adv",
        }.issubset(set(GRPOLossConfig.model_fields.keys()))

        # J-19 免 Ref 配置与 KL 锚定配置均合法放行。
        ref_free = _j19_loss_cfg()
        assert ref_free.use_kl_loss is False
        assert ref_free._protocol_regularization_enabled is True
        kl_anchored = GRPOLossConfig(
            policy_loss_cfg=dict(POLICY_CFG),
            use_kl_loss=True,
            kl_loss_coef=0.01,
            kl_loss_type="low_var_kl",
            proto_skeleton_pg_scale=0.0,
        )
        assert kl_anchored._protocol_regularization_enabled is True

    @pytest.mark.parametrize("loss_reduction", ["token", "sample"])
    @pytest.mark.parametrize("mode", ["eager", "chunk"])
    def test_huber_floor_three_regimes_analytic_vs_autograd(self, loss_reduction: str, mode: str) -> None:
        # 逐位校验 Huber floor 健康区(p=0.995, grad=0)、二次过渡区(p=0.96)与线性饱和区(p=1e-4)的解析梯度。
        # 示例 (tau=-0.01, delta=0.05, c=0.20):
        #   p=0.995 -> d=0 -> grad=0
        #   p=0.96  -> d=0.03082 <= delta -> dL/dz_y = -w*c*(d/delta)*(1-p)
        #   p=1e-4  -> d=9.2003  >  delta -> dL/dz_y = -w*c*(1-p) (严格有界，无 1/p 爆炸)
        tau, delta, coef = -0.01, 0.05, 0.20
        vocab = 4
        target_ids = [1, 2, 3]
        probs = [0.995, 0.96, 1e-4]

        # 构造精确概率分布的 logits（head_weight=I，使 hidden.grad 精确等于 dL/dlogits）。
        logits_rows = []
        for y, p in zip(target_ids, probs):
            other_p = (1.0 - p) / (vocab - 1)
            row = [math.log(other_p)] * vocab
            row[y] = math.log(p)
            logits_rows.append(row)
        hidden = torch.tensor([logits_rows], dtype=torch.float32, requires_grad=True)
        head_weight = torch.eye(vocab, dtype=torch.float32)

        cfg = _j19_loss_cfg(
            loss_reduction=loss_reduction,
            mode=mode,
            chunk_size=2 if mode == "chunk" else None,
            proto_skeleton_pg_scale=0.0,
            proto_floor_coef=coef,
            proto_floor_logprob=tau,
            proto_floor_delta=delta,
        )
        data: dict = {
            "shifted_labels": torch.tensor([target_ids], dtype=torch.long),
            "advantages": torch.tensor([[1.5, -2.0, 0.8]], dtype=torch.float32),
            "old_logprobs": torch.tensor([[math.log(p) for p in probs]], dtype=torch.float32),
            "proto_token_class": torch.tensor([[VALID_PROTO, VALID_PROTO, VALID_PROTO]], dtype=torch.int8),
            "proto_clean_mask": torch.tensor([[True, True, True]], dtype=torch.bool),
        }
        if loss_reduction == "sample":
            # Trial A 含 token 0,1 (count=2 -> w=1/4)；Trial B 含 token 2 (count=1 -> w=1/2)。
            data["trial_grad_tokens"] = torch.tensor([[2, 2, 1]], dtype=torch.int32)
            token_weights = [0.25, 0.25, 0.50]
        else:
            token_weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

        ctx = cast(GRPOLossContext, cfg.build(data, device="cpu"))
        assert ctx is not None
        GRPOLossContext.build_batches([ctx])
        loss, _ = ctx.forward(hidden, head_weight)
        loss.backward()
        assert hidden.grad is not None

        expected_loss = 0.0
        expected_grad = torch.zeros_like(hidden)
        for idx, (y, p, w) in enumerate(zip(target_ids, probs, token_weights)):
            other_p = (1.0 - p) / (vocab - 1)
            log_p = math.log(p)
            deficit = max(tau - log_p, 0.0)
            if deficit == 0.0:
                huber_val = 0.0
                dh_dlogp = 0.0
            elif deficit <= delta:
                huber_val = 0.5 * deficit * deficit / delta
                dh_dlogp = -(deficit / delta)
            else:
                huber_val = deficit - 0.5 * delta
                dh_dlogp = -1.0
            expected_loss += w * coef * huber_val
            scale = w * coef * dh_dlogp
            for j in range(vocab):
                prob_j = p if j == y else other_p
                expected_grad[0, idx, j] = scale * ((1.0 if j == y else 0.0) - prob_j)

        assert float(loss.item()) == pytest.approx(expected_loss, abs=1e-6)
        torch.testing.assert_close(hidden.grad, expected_grad, atol=1e-6, rtol=1e-5)
        # 健康区梯度严格为 0。
        assert torch.all(hidden.grad[0, 0] == 0.0)

    @pytest.mark.parametrize("loss_reduction", ["token", "sample"])
    def test_huber_floor_skips_non_skeleton_dirty_traj_and_survives_kpop_mask(self, loss_reduction: str) -> None:
        # 非骨架 3 类与脏轨骨架梯度严格为 0；KPop 掩掉 token_id=7 时 kl_pre_is_mask=True 精确推高 token 7 而非 token 0。
        # 示例:
        #   pre_is_shifted_labels=[3, 7], post_is shifted_labels=[3, -100] (token 7 为干净 VALID_PROTO)
        #   kl_pre_is_mask=True  -> dL/dz[pos=1, tok=7] < 0, dL/dz[pos=1, tok=0] > 0 (防错取 token 0)
        #   kl_pre_is_mask=False -> dL/dz[pos=1, :] == 0
        vocab = 10
        head_weight = torch.eye(vocab, dtype=torch.float32)

        # Part A: CONTENT / MALFORMED_PROTO / VALID_PROTO_BOUNDARY 与脏轨 VALID_PROTO 全部跳过 Huber floor。
        cfg_a = _j19_loss_cfg(loss_reduction=loss_reduction, proto_floor_coef=0.5)
        hidden_a = torch.zeros(1, 4, vocab, requires_grad=True)  # 均匀分布 log p = -ln(10) << -0.01
        data_a: dict = {
            "shifted_labels": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "advantages": torch.zeros(1, 4, dtype=torch.float32),
            "old_logprobs": torch.full((1, 4), -math.log(vocab), dtype=torch.float32),
            "proto_token_class": torch.tensor(
                [[CONTENT, MALFORMED_PROTO, VALID_BOUNDARY, VALID_PROTO]], dtype=torch.int8
            ),
            "proto_clean_mask": torch.tensor([[True, True, True, False]], dtype=torch.bool),
        }
        if loss_reduction == "sample":
            data_a["trial_grad_tokens"] = torch.tensor([[4, 4, 4, 4]], dtype=torch.int32)
        ctx_a = cast(GRPOLossContext, cfg_a.build(data_a, device="cpu"))
        assert ctx_a is not None
        GRPOLossContext.build_batches([ctx_a])
        loss_a, _ = ctx_a.forward(hidden_a, head_weight)
        loss_a.backward()
        assert loss_a.item() == pytest.approx(0.0, abs=1e-7)
        assert hidden_a.grad is not None and torch.all(hidden_a.grad == 0.0)

        # Part B: KPop 掩码位置 (pos=1, pre-IS label=7, post-IS label=-100)，token 0 概率 0.90、token 7 概率 0.01。
        p0, p7 = 0.90, 0.01
        other = (1.0 - p0 - p7) / (vocab - 2)
        row_kpop = [math.log(other)] * vocab
        row_kpop[0] = math.log(p0)
        row_kpop[7] = math.log(p7)

        for kl_pre_is_mask in (True, False):
            cfg_b = _j19_loss_cfg(
                loss_reduction=loss_reduction,
                kl_pre_is_mask=kl_pre_is_mask,
                proto_floor_coef=0.20,
                proto_floor_logprob=-0.01,
                proto_floor_delta=0.05,
            )
            hidden_b = torch.tensor([[[0.0] * vocab, row_kpop]], dtype=torch.float32, requires_grad=True)
            data_b: dict = {
                "shifted_labels": torch.tensor([[3, 7]], dtype=torch.long),
                "advantages": torch.zeros(1, 2, dtype=torch.float32),
                "proto_token_class": torch.tensor([[CONTENT, VALID_PROTO]], dtype=torch.int8),
                "proto_clean_mask": torch.tensor([[True, True]], dtype=torch.bool),
            }
            if loss_reduction == "sample":
                data_b["trial_grad_tokens"] = torch.tensor([[2, 2]], dtype=torch.int32)
            ctx_b = cast(GRPOLossContext, cfg_b.build(data_b, device="cpu"))
            assert ctx_b is not None
            post_is_labels = torch.tensor([[3, -100]], dtype=torch.long)
            old_lp = torch.tensor([[-math.log(vocab), math.log(p7)]], dtype=torch.float32)
            ctx_b.bind_actor_snapshot(ActorSnapshot(post_is_labels, old_lp, None, None))
            GRPOLossContext.build_batches([ctx_b])
            loss_b, _ = ctx_b.forward(hidden_b, head_weight)
            loss_b.backward()
            assert hidden_b.grad is not None

            if kl_pre_is_mask:
                # token 7 处于饱和区 (log p7 = -4.605 << -0.06)，梯度为 -w * c * (1 - p7) < 0；
                # token 0 获得正梯度 +w * c * p0 > 0，证明未误把 -100 裁成 token 0。
                w = 0.5 if loss_reduction == "sample" else 1.0  # post-IS global_grad_tokens = 1
                expected_grad_7 = -w * 0.20 * (1.0 - p7)
                expected_grad_0 = w * 0.20 * p0
                assert hidden_b.grad[0, 1, 7].item() == pytest.approx(expected_grad_7, abs=1e-5)
                assert hidden_b.grad[0, 1, 0].item() == pytest.approx(expected_grad_0, abs=1e-5)
                assert hidden_b.grad[0, 1, 7].item() < -1e-2
                assert hidden_b.grad[0, 1, 0].item() > 1e-2
            else:
                assert torch.all(hidden_b.grad[0, 1] == 0.0)

    @pytest.mark.parametrize("loss_reduction", ["token", "sample"])
    def test_audit_mode_keeps_post_is_kl_until_protocol_regularization_enabled(self, loss_reduction: str) -> None:
        # 纯 audit 模式（无协议正则开关）下 kl_pre_is_mask=True 必须与 off 逐 bit 一致，仅在开启协议正则后切至 pre-IS。
        # 示例 (pre_is=[3, 7, 5], post_is=[3, -100, 5], pos=1 为 KPop 掩掉的 VALID_PROTO token 7):
        #   纯 audit (4 开关全关) vs off: loss & logits.grad 逐 bit 相等、pos=1 梯度为 0、Ref 均收 [3, -100, 5]
        #   开启 proto_floor_coef=0.05:  _use_pre_is_kl_mask=True，pre-IS KL+Huber 精确作用于 pos=1，Ref 收 [3, 7, 5]
        vocab = 10
        head_weight = torch.eye(vocab, dtype=torch.float32)
        p0, p7, p5 = 0.90, 0.01, 0.995
        other_kpop = (1.0 - p0 - p7) / (vocab - 2)
        row_kpop = [math.log(other_kpop)] * vocab
        row_kpop[0] = math.log(p0)
        row_kpop[7] = math.log(p7)
        other_healthy = (1.0 - p5) / (vocab - 1)
        row_healthy = [math.log(other_healthy)] * vocab
        row_healthy[5] = math.log(p5)
        logits_init = torch.tensor([[[0.0] * vocab, row_kpop, row_healthy]], dtype=torch.float32)

        pre_is_labels = torch.tensor([[3, 7, 5]], dtype=torch.long)
        post_is_labels = torch.tensor([[3, -100, 5]], dtype=torch.long)
        advantages = torch.tensor([[0.5, 1.0, -0.5]], dtype=torch.float32)
        old_lp = torch.tensor([[-math.log(vocab), math.log(p7), math.log(p5)]], dtype=torch.float32)
        ref_lp = torch.tensor([[-0.5, -0.5, -0.5]], dtype=torch.float32)
        proto_cls = torch.tensor([[CONTENT, VALID_PROTO, VALID_PROTO]], dtype=torch.int8)
        proto_clean = torch.tensor([[True, True, True]], dtype=torch.bool)

        def _make_data(*, with_proto: bool) -> dict[str, Any]:
            data: dict[str, Any] = {
                "shifted_labels": pre_is_labels.clone(),
                "advantages": advantages.clone(),
            }
            if loss_reduction == "sample":
                data["trial_grad_tokens"] = torch.tensor([[3, 3, 3]], dtype=torch.int32)
            if with_proto:
                data["proto_token_class"] = proto_cls.clone()
                data["proto_clean_mask"] = proto_clean.clone()
            return data

        audit_cfg = GRPOLossConfig(
            policy_loss_cfg=dict(POLICY_CFG),
            loss_reduction=loss_reduction,
            use_kl_loss=True,
            kl_loss_coef=0.01,
            kl_loss_type="k2",
            kl_pre_is_mask=True,
        )
        assert audit_cfg._protocol_regularization_enabled is False

        # 1) 纯 audit 与 off 在含 KPop 屏蔽位的同一输入上，前向总 loss 与 logits.grad 逐 bit 相等。
        ctx_audit = cast(GRPOLossContext, audit_cfg.build(_make_data(with_proto=True), device="cpu"))
        ctx_off = cast(GRPOLossContext, audit_cfg.build(_make_data(with_proto=False), device="cpu"))
        assert ctx_audit is not None and ctx_off is not None
        assert ctx_audit.loss_kwargs.pre_is_valid_mask is not None
        assert ctx_audit.loss_kwargs.pre_is_shifted_labels is not None
        assert ctx_off.loss_kwargs.pre_is_valid_mask is None
        assert ctx_off.loss_kwargs.pre_is_shifted_labels is None

        snapshot = ActorSnapshot(post_is_labels, old_lp, None, ref_lp)
        ctx_audit.bind_actor_snapshot(snapshot)
        ctx_off.bind_actor_snapshot(snapshot)
        GRPOLossContext.build_batches([ctx_audit])
        GRPOLossContext.build_batches([ctx_off])

        hidden_audit = logits_init.clone().requires_grad_(True)
        hidden_off = logits_init.clone().requires_grad_(True)
        loss_audit, _ = ctx_audit.forward(hidden_audit, head_weight)
        loss_off, _ = ctx_off.forward(hidden_off, head_weight)
        loss_audit.backward()
        loss_off.backward()

        assert hidden_audit.grad is not None and hidden_off.grad is not None
        assert torch.equal(loss_audit, loss_off)
        assert torch.equal(hidden_audit.grad, hidden_off.grad)
        assert torch.all(hidden_audit.grad[0, 1] == 0.0)
        assert audit_cfg._use_pre_is_kl_mask is False

        # Stage-1 ProtoPolicyStats 在纯 audit 下保留 KPop 丢弃率，同时 anchor_valid_mask 与 post-IS 口径一致。
        stats_audit = ProtoPolicyStats()
        stats_audit.accumulate(ctx_audit, loss_cfg=audit_cfg)
        metrics_audit = stats_audit.finalize(device="cpu", loss_cfg=audit_cfg)
        assert metrics_audit is not None
        assert metrics_audit["tool_protocol/kpop_dropped_ratio_valid_proto"] == pytest.approx(0.5)
        assert metrics_audit["tool_protocol/vp_skeleton_floor_active_ratio"] == pytest.approx(0.0)

        # 2) ActorWorker._stage_ref_logprobs 在纯 audit 与 off 下传给 _forward_ref_logprobs 的标签均为 post-IS。
        unit_mesh = {"dp": SimpleNamespace(size=lambda: 1), "sp": SimpleNamespace(size=lambda: 1)}
        fake_engine = MagicMock()
        fake_engine.model.compile_cfg = None

        def _capture_stage_ref_labels(loss_cfg: GRPOLossConfig, *, with_proto: bool) -> list[list[int]]:
            seen_labels: list[torch.Tensor] = []

            class _FakeRefModel:
                def to_device(self, _device: Any) -> None:
                    pass

                def __call__(self, *, seq_ctx: Any, loss_ctx: dict[str, Any]) -> dict[str, torch.Tensor]:
                    labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                    seen_labels.append(labels.clone())
                    return {"loss": torch.full_like(labels, -0.5, dtype=torch.float32)}

            state = _make_state(
                prompt_ids=[1],
                response_ids=[3, 7, 5],
                proto_token_class=[CONTENT, CONTENT, VALID_PROTO, VALID_PROTO] if with_proto else None,
            )
            batch = _make_batch(
                [state],
                pack_max_length=3,
                pack_loss_keys=["proto_token_class", "proto_clean_mask"] if with_proto else [],
                trial_supervised_tokens=[3] if loss_reduction == "sample" else None,
            )
            batch.set_advantages([1.0])
            ref_actor, _, _ = _build_test_actor_worker(
                loss_cfg,
                engine=fake_engine,
                data_mesh=unit_mesh,
                logger_name="test_audit_stage_ref",
                ref_model=_FakeRefModel(),
            )
            ref_actor._global_grad_tokens = torch.tensor(2.0)
            snapshots: dict[tuple[int, ...], ActorSnapshot] = {(0,): ActorSnapshot(post_is_labels, old_lp, None, None)}
            with patch("torch.distributed.all_reduce", lambda *args, **kwargs: None):
                ref_actor._stage_ref_logprobs(batch, snapshots)
            assert len(seen_labels) == 1
            return seen_labels[0].tolist()

        assert _capture_stage_ref_labels(audit_cfg, with_proto=True) == [[3, -100, 5]]
        assert _capture_stage_ref_labels(audit_cfg, with_proto=False) == [[3, -100, 5]]

        # 3) 开启任意协议正则（proto_floor_coef=0.05）后 _use_pre_is_kl_mask=True，pre-IS KL 与 Huber floor 均生效。
        active_cfg = GRPOLossConfig(
            policy_loss_cfg=dict(POLICY_CFG),
            loss_reduction=loss_reduction,
            use_kl_loss=True,
            kl_loss_coef=0.01,
            kl_loss_type="k2",
            kl_pre_is_mask=True,
            proto_floor_coef=0.05,
        )
        assert active_cfg._protocol_regularization_enabled is True
        assert active_cfg._use_pre_is_kl_mask is True

        ctx_active = cast(GRPOLossContext, active_cfg.build(_make_data(with_proto=True), device="cpu"))
        assert ctx_active is not None
        ctx_active.bind_actor_snapshot(snapshot)
        GRPOLossContext.build_batches([ctx_active])

        hidden_active = logits_init.clone().requires_grad_(True)
        loss_active, _ = ctx_active.forward(hidden_active, head_weight)
        loss_active.backward()
        assert hidden_active.grad is not None

        w = (1.0 / 3.0) if loss_reduction == "sample" else (1.0 / 2.0)
        log_p7 = math.log(p7)
        expected_kl_delta = w * 0.01 * 0.5 * ((log_p7 - (-0.5)) ** 2)
        expected_floor_delta = w * 0.05 * ((-0.01 - log_p7) - 0.5 * 0.05)
        assert (loss_active.item() - loss_off.item()) == pytest.approx(
            expected_kl_delta + expected_floor_delta, abs=1e-5
        )
        expected_dloss_dlogp7 = w * (0.01 * (log_p7 - (-0.5)) - 0.05)
        assert hidden_active.grad[0, 1, 7].item() == pytest.approx(expected_dloss_dlogp7 * (1.0 - p7), abs=1e-5)
        assert hidden_active.grad[0, 1, 0].item() == pytest.approx(expected_dloss_dlogp7 * (-p0), abs=1e-5)
        assert hidden_active.grad[0, 1, 7].item() < -1e-2
        assert hidden_active.grad[0, 1, 0].item() > 1e-2

        stats_active = ProtoPolicyStats()
        stats_active.accumulate(ctx_active, loss_cfg=active_cfg)
        metrics_active = stats_active.finalize(device="cpu", loss_cfg=active_cfg)
        assert metrics_active is not None
        assert metrics_active["tool_protocol/vp_skeleton_floor_active_ratio"] == pytest.approx(0.5)
        assert _capture_stage_ref_labels(active_cfg, with_proto=True) == [[3, 7, 5]]


class TestFourClassAdvantageRoutingAndBoundaryBalance:
    """4 类优势调制与组内边界双侧零和收缩配平。"""

    def test_four_class_pg_advantage_routing(self) -> None:
        # 验证 4 类 token 优势独立调制且不原地污染 loss_kwargs.advantages。
        # 示例:
        #   raw adv: [CONTENT:+1.0, VALID_PROTO:-2.0, MALFORMED:+1.5, MALFORMED:-1.5, BOUNDARY:+2.0(scale=0.25)]
        #   eff adv: [       +1.0,              0.0,            0.0,           -1.5,                +0.5]
        vocab = 6
        head_weight = torch.eye(vocab, dtype=torch.float32)
        # 令 VALID_PROTO (pos=1) 处于健康区 (p > 0.995)，隔离纯 PG 优势路由效果。
        logits_rows = [
            [0.2, 0.5, -0.3, 0.1, -0.2, 0.0],
            [0.0, 0.0, 8.0, 0.0, 0.0, 0.0],  # target=2, p ≈ 0.9983 > exp(-0.01)
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.0],
            [-0.1, 0.2, -0.3, 0.0, 0.5, 0.1],
            [0.3, 0.1, -0.1, 0.2, -0.4, 0.6],
        ]
        hidden_proto = torch.tensor([logits_rows], dtype=torch.float32, requires_grad=True)
        hidden_ref = torch.tensor([logits_rows], dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        with torch.no_grad():
            old_lp = gather_logprobs(hidden_proto, labels) - 0.02

        raw_adv = torch.tensor([[1.0, -2.0, 1.5, -1.5, 2.0]], dtype=torch.float32)
        cfg_proto = _j19_loss_cfg(
            proto_skeleton_pg_scale=0.0,
            proto_floor_coef=0.20,
            forbid_malformed_proto_pos_adv=True,
            balance_proto_boundary_adv=True,
        )
        ctx_proto = cast(
            GRPOLossContext,
            cfg_proto.build(
                {
                    "shifted_labels": labels,
                    "advantages": raw_adv.clone(),
                    "old_logprobs": old_lp,
                    "proto_token_class": torch.tensor(
                        [[CONTENT, VALID_PROTO, MALFORMED_PROTO, MALFORMED_PROTO, VALID_BOUNDARY]],
                        dtype=torch.int8,
                    ),
                    "proto_clean_mask": torch.tensor([[True, True, True, True, True]], dtype=torch.bool),
                    "proto_boundary_adv_scale": torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.25]], dtype=torch.float32),
                },
                device="cpu",
            ),
        )
        assert ctx_proto is not None
        GRPOLossContext.build_batches([ctx_proto])
        loss_proto, _ = ctx_proto.forward(hidden_proto, head_weight)
        loss_proto.backward()

        # 与显式等效优势的纯 GRPO 对照，逐位一致。
        cfg_ref = GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG))
        ctx_ref = cast(
            GRPOLossContext,
            cfg_ref.build(
                {
                    "shifted_labels": labels,
                    "advantages": torch.tensor([[1.0, 0.0, 0.0, -1.5, 0.5]], dtype=torch.float32),
                    "old_logprobs": old_lp,
                },
                device="cpu",
            ),
        )
        assert ctx_ref is not None
        GRPOLossContext.build_batches([ctx_ref])
        loss_ref, _ = ctx_ref.forward(hidden_ref, head_weight)
        loss_ref.backward()

        torch.testing.assert_close(loss_proto, loss_ref, atol=1e-6, rtol=1e-5)
        assert hidden_proto.grad is not None and hidden_ref.grad is not None
        torch.testing.assert_close(hidden_proto.grad, hidden_ref.grad, atol=1e-6, rtol=1e-5)
        # VALID_PROTO (pos=1) 与 MALFORMED_PROTO 正优势 (pos=2) 梯度严格为 0。
        assert torch.all(hidden_proto.grad[0, 1] == 0.0)
        assert torch.all(hidden_proto.grad[0, 2] == 0.0)
        # MALFORMED_PROTO 负优势 (pos=3) 保留惩罚梯度。
        assert hidden_proto.grad[0, 3].abs().sum().item() > 0.0
        # 绝不原地修改 loss_kwargs.advantages。
        torch.testing.assert_close(ctx_proto.loss_kwargs.advantages, raw_adv)

    def test_controller_group_boundary_zero_sum_balance_and_dp_sp_parity(self) -> None:
        # 非对称组双侧收缩配平后 s_g in [0,1] 且 |net_bnd_adv| < 1e-5，单边组收缩至 0；fit 仅算一次优势并注入全局键。
        # 示例:
        #   Group 1: 2 正样本(各 40 边界位) vs 6 负样本(各 150 边界位) -> W+ < W-, s+ ≈ 1.0, s- ≈ W+/W-
        #   Group 2: 1 正样本(10 边界位) vs 1 负样本(0 边界位) -> 单边归零 s+ = 0.0
        def _bnd_state(rid: int, gid: int, reward: float, n_bnd: int) -> RolloutState:
            prompt = [1]
            resp = [2] * max(n_bnd, 1)
            proto = [CONTENT] + [VALID_BOUNDARY] * n_bnd + [CONTENT] * (len(resp) - n_bnd)
            return _make_state(
                rollout_id=rid,
                group_id=gid,
                prompt_ids=prompt,
                response_ids=resp,
                reward_score=reward,
                proto_token_class=proto,
            )

        group_asym = [_bnd_state(i, 1, 1.0, 40) for i in range(2)] + [_bnd_state(2 + i, 1, 0.0, 150) for i in range(6)]
        group_one_sided = [_bnd_state(10, 2, 1.0, 10), _bnd_state(11, 2, 0.0, 0)]

        base_estimator = GRPOAdvantageConfig().build()
        call_count = 0
        orig_compute = base_estimator.compute

        def _counting_compute(rewards, reps):
            nonlocal call_count
            call_count += 1
            return orig_compute(rewards, reps)

        workers = [MagicMock(), MagicMock()]
        workers[0].get_worker_cfg.remote.return_value = SimpleNamespace(
            optimizer_steps=1,
            pack_strategy="lpt",
            pack_seed=0,
            pack_extra_buffer_size=0,
            loss_cfg=_j19_loss_cfg(balance_proto_boundary_adv=True),
        )
        workers[0].get_data_replicate_size.remote.return_value = 1
        for w in workers:
            w.actor_fit.remote.return_value = {"train_entropy": 0.0, "train_metrics": []}

        controller = TrainingController(workers=cast(Any, workers), advantage_estimator=base_estimator)
        with (
            patch.object(base_estimator, "compute", side_effect=_counting_compute),
            patch("ray.get", side_effect=lambda v, timeout=None: v),
            patch("ray.put", side_effect=lambda v: v),
        ):
            controller.fit([group_asym, group_one_sided], pack_max_length=2000, rollout_idx=1)

        # 复用 precomputed_advantages：2 个组只调用 2 次 estimator.compute（绝不重复采样）。
        assert call_count == 2

        # _loaded_batch 收到全局 pack_loss_keys 已含 proto_boundary_adv_scale 且两 worker 完全一致。
        loaded_attrs = [w.load_train_batch.remote.call_args.args[2] for w in workers]
        for attr in loaded_attrs:
            assert "proto_token_class" in attr["pack_loss_keys"]
            assert "proto_clean_mask" in attr["pack_loss_keys"]
            assert "proto_boundary_adv_scale" in attr["pack_loss_keys"]
        assert loaded_attrs[0]["pack_loss_keys"] == loaded_attrs[1]["pack_loss_keys"]

        # 核验非对称组 Group 1 的双侧零和配平精度。
        advs_g1 = base_estimator.compute(torch.tensor([1.0] * 2 + [0.0] * 6), group_asym).tolist()
        for state in group_asym:
            assert 0.0 <= state.proto_boundary_adv_scale <= 1.0
        net_bnd_g1 = sum(
            adv * state.proto_boundary_adv_scale * (40 if i < 2 else 150)
            for i, (state, adv) in enumerate(zip(group_asym, advs_g1))
        )
        assert abs(net_bnd_g1) < 1e-5
        assert group_asym[0].proto_boundary_adv_scale == pytest.approx(1.0, abs=1e-5)
        assert group_asym[2].proto_boundary_adv_scale < 0.5

        # 核验单边组 Group 2 自动收缩至 0.0。
        assert group_one_sided[0].proto_boundary_adv_scale == 0.0
        assert group_one_sided[1].proto_boundary_adv_scale == 0.0


class TestRefFreeObservabilityAndRolloutIsMerge:
    """Stage 1 跨 Rank 规约、早警标量与 merge_rollout_is_metrics。"""

    def test_j19_actor_keeps_has_ref_false_and_reduces_proto_stats_across_dp_sp(self, tmp_path) -> None:
        # 1) J-19 免 Ref 配置下 ActorWorker._has_ref=False 且不调用 build_frozen_model；
        # 2) DP=2 × SP=2 真实 Gloo 下 9 项协议指标（token & sample 双归约）与解析真值一致、零重复零遗漏；
        # 3) use_kl_loss=True 时 _stage_ref_logprobs 按 kl_pre_is_mask 选取 pre_is_shifted_labels。
        loss_cfg = _j19_loss_cfg()
        fake_engine = MagicMock()
        fake_engine.model.compile_cfg = None
        unit_mesh = {"dp": SimpleNamespace(size=lambda: 1), "sp": SimpleNamespace(size=lambda: 1)}
        actor, _, mock_build_ref = _build_test_actor_worker(
            loss_cfg,
            engine=fake_engine,
            data_mesh=unit_mesh,
            logger_name="test_actor_no_ref",
        )
        assert actor._has_ref is False
        mock_build_ref.assert_not_called()

        # Stage 2 _stage_ref_logprobs 按 kl_pre_is_mask 决定传给 Ref 模型的标签。
        for kl_pre_is_mask in (True, False):
            kl_cfg = _j19_loss_cfg(
                use_kl_loss=True, kl_loss_coef=0.01, kl_loss_type="k2", kl_pre_is_mask=kl_pre_is_mask
            )
            state = _make_state(
                prompt_ids=[1],
                response_ids=[3, 7],
                proto_token_class=[CONTENT, CONTENT, VALID_PROTO],
            )
            batch = _make_batch(
                [state],
                pack_max_length=2,
                pack_loss_keys=["proto_token_class", "proto_clean_mask"],
            )
            batch.set_advantages([1.0])
            seen_labels: list[torch.Tensor] = []

            class _FakeRefModel:
                def to_device(self, _device: Any) -> None:
                    pass

                def __call__(self, *, seq_ctx: Any, loss_ctx: dict[str, Any]) -> dict[str, torch.Tensor]:
                    labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                    seen_labels.append(labels.clone())
                    return {"loss": torch.full_like(labels, -0.5, dtype=torch.float32)}

            ref_actor, _, mock_ref_builder = _build_test_actor_worker(
                kl_cfg,
                engine=fake_engine,
                data_mesh=unit_mesh,
                logger_name="test_stage_ref",
                ref_model=_FakeRefModel(),
            )
            mock_ref_builder.assert_called_once()
            ref_actor._global_grad_tokens = torch.tensor(1.0)
            post_is_labels = torch.tensor([[3, -100]], dtype=torch.long)
            snapshots: dict[tuple[int, ...], ActorSnapshot] = {
                (0,): ActorSnapshot(post_is_labels, torch.tensor([[-0.5, -0.5]]), None, None)
            }
            with patch("torch.distributed.all_reduce", lambda *args, **kwargs: None):
                ref_actor._stage_ref_logprobs(batch, snapshots)
            assert len(seen_labels) == 1
            if kl_pre_is_mask:
                assert seen_labels[0].tolist() == [[3, 7]]
            else:
                assert seen_labels[0].tolist() == [[3, -100]]

        # 真实 4 进程 Gloo DP=2 × SP=2 跨 rank 规约（含 token 与 sample 两种归约及空 pack ()）。
        mp.spawn(_dp_sp_proto_stats_worker, args=((tmp_path / "dp_sp_store").as_uri(),), nprocs=4)

        # 验证 BaseRLTrainer._log_step 合入 tool_protocol_metrics 与 Controller data_info 路径。
        recorded: list[dict[str, float]] = []
        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer.__dict__.update(
            _benchmark_training_samples=0,
            _benchmark_training_tokens=0,
            _display_all_workers_log=False,
            _total_train_steps=10,
            _distillation=SimpleNamespace(
                timing_scalars=lambda items: {},
                metric_scalars=lambda metrics: {},
            ),
            _exp_tracker=SimpleNamespace(
                add_scalars=lambda *, tag_scalar_dict, global_step: recorded.append(dict(tag_scalar_dict))
            ),
            logger=logging.getLogger("test_rl_trainer_log"),
        )
        with (
            patch.object(trainer, "_compute_benchmark_metrics", return_value=None),
            patch.object(trainer, "_log_mini_batch_metrics", return_value=None),
            patch("xtuner.v1.train.rl_trainer.log_memory_event"),
        ):
            trainer._log_step(
                train_step=1,
                train_info={
                    "data_info": {
                        "training_samples": 2,
                        "training_tokens": 10,
                        "tool_protocol/malformed_traj_rate": 0.25,
                    },
                    "workers_log_item": [
                        {
                            "train_entropy": 0.5,
                            "train_metrics": [],
                            "sft_train_metrics": {},
                            "tool_protocol_metrics": {
                                "tool_protocol/vp_skeleton_mlp": -0.02,
                                "tool_protocol/vp_skeleton_floor_loss": 0.004,
                            },
                        }
                    ],
                },
                eval_info={},
                produce_result=ProduceBatchResult(rollout_states=[]),
                step_timer_dict={},
            )
        assert len(recorded) == 1
        assert recorded[0]["response/tool_protocol/malformed_traj_rate"] == pytest.approx(0.25)
        assert recorded[0]["tool_protocol/vp_skeleton_mlp"] == pytest.approx(-0.02)
        assert recorded[0]["tool_protocol/vp_skeleton_floor_loss"] == pytest.approx(0.004)

    def test_proto_policy_stats_standalone_and_base_loss_defaults(self) -> None:
        # D1 & F3: ProtoPolicyStats 脱离 ActorWorker 独立实例化、累加与规约，且非 GRPO BaseRLLossConfig 暴露统一只读协议默认值。
        # 示例:
        #   1) 无协议 token -> finalize 返回 None；有协议 token -> 返回完整 9 项指标且与解析值一致
        #   2) OrealLossConfig.kl_pre_is_mask is False 且不污染 model_fields / model_dump() / extra="forbid"
        oreal_cfg = OrealLossConfig(policy_loss_cfg=dict(POLICY_CFG))
        assert oreal_cfg.kl_pre_is_mask is False
        assert oreal_cfg.balance_proto_boundary_adv is False
        assert oreal_cfg.proto_floor_coef == 0.0
        assert oreal_cfg.proto_floor_logprob == -0.01
        assert oreal_cfg.proto_floor_delta == 0.05
        assert oreal_cfg._protocol_regularization_enabled is False
        assert "kl_pre_is_mask" not in OrealLossConfig.model_fields
        assert "kl_pre_is_mask" not in oreal_cfg.model_dump()
        with pytest.raises(ValidationError):
            OrealLossConfig(policy_loss_cfg=dict(POLICY_CFG), **cast(Any, {"kl_pre_is_mask": True}))

        plain_cfg = GRPOLossConfig(policy_loss_cfg=dict(POLICY_CFG))
        plain_ctx = plain_cfg.build(
            {
                "shifted_labels": torch.tensor([[1, 2]], dtype=torch.long),
                "advantages": torch.tensor([[1.0, -1.0]], dtype=torch.float32),
                "old_logprobs": torch.tensor([[-0.2, -0.3]], dtype=torch.float32),
            },
            device="cpu",
        )
        assert plain_ctx is not None
        empty_stats = ProtoPolicyStats()
        empty_stats.accumulate(plain_ctx, loss_cfg=plain_cfg)
        assert empty_stats.finalize(device="cpu", loss_cfg=plain_cfg) is None

        j19_cfg = _j19_loss_cfg(proto_floor_coef=0.20, proto_floor_logprob=-0.01, proto_floor_delta=0.05)
        proto_ctx = j19_cfg.build(
            {
                "shifted_labels": torch.tensor([[2, 3, 4]], dtype=torch.long),
                "advantages": torch.tensor([[2.0, 2.0, -1.0]], dtype=torch.float32),
                "old_logprobs": torch.tensor([[-0.005, -0.04, -0.10]], dtype=torch.float32),
                "proto_token_class": torch.tensor([[VALID_PROTO, VALID_PROTO, VALID_BOUNDARY]], dtype=torch.int8),
                "proto_clean_mask": torch.tensor([[True, True, True]], dtype=torch.bool),
                "proto_boundary_adv_scale": torch.tensor([[1.0, 1.0, 0.5]], dtype=torch.float32),
            },
            device="cpu",
        )
        assert proto_ctx is not None
        standalone = ProtoPolicyStats()
        standalone.accumulate(proto_ctx, loss_cfg=j19_cfg)
        metrics = standalone.finalize(device="cpu", loss_cfg=j19_cfg)
        assert metrics is not None
        assert metrics["tool_protocol/vp_skeleton_mlp"] == pytest.approx((-0.005 - 0.04) / 2.0)
        assert metrics["tool_protocol/valid_proto_min_logprob"] == pytest.approx(-0.04)
        assert metrics["tool_protocol/vp_boundary_mlp"] == pytest.approx(-0.10)
        assert metrics["tool_protocol/vp_boundary_raw_net_adv_sum"] == pytest.approx(-1.0)
        assert metrics["tool_protocol/vp_boundary_pg_net_adv_sum"] == pytest.approx(-0.5)
        assert metrics["tool_protocol/vp_skeleton_floor_active_ratio"] == pytest.approx(0.5)
        expected_huber = 0.5 * (0.03**2) / 0.05
        assert metrics["tool_protocol/vp_skeleton_floor_loss"] == pytest.approx(expected_huber * 0.20 / 3.0)

    def test_controller_rollout_protocol_scalars_coexist_with_glm(self) -> None:
        # 验证 J-19 早警率/gate_zero_var_group_ratio/violations 精确聚合，且与 GLM 协议统计同批共存零覆盖。
        # 示例:
        #   Group 1: raw [1.0, 0.0] -> gated [0.0, 0.0] (方差被压零)
        #   Group 2: raw [1.0, 0.0] -> gated [1.0, 0.0] (保留方差)
        #   => gate_zero_var_group_ratio = 1 / 2 = 0.5
        states = [
            _make_state(
                rollout_id=0,
                group_id=1,
                reward_score=0.0,
                extra_fields={
                    "tool_protocol": {
                        "family": "qwen3_5",
                        "audited_turns": 2,
                        "malformed_turns": 1,
                        "session_malformed_turns": 1,
                        "is_malformed_traj": True,
                        "violations": {"unclosed_tool_call": 1},
                        "raw_task_reward": 1.0,
                        "gated_reward": 0.0,
                        "gate_triggered": True,
                        "any_turn_truncated": True,
                        "truncated_turn_count": 1,
                        "empty_param_turns": 1,
                        "truncated_heredoc_turns": 1,
                        "think_proto_tag_turns": 0,
                    },
                    "glm_tool_protocol_stats": {
                        "audited_tokens": 10,
                        "student_error_tokens": 2,
                        "masked_error_tokens": 2,
                        "error_tokens_by_reason": {"missing_required": 2},
                    },
                },
            ),
            _make_state(
                rollout_id=1,
                group_id=1,
                reward_score=0.0,
                extra_fields={
                    "tool_protocol": {
                        "family": "qwen3_5",
                        "audited_turns": 2,
                        "malformed_turns": 0,
                        "session_malformed_turns": 0,
                        "is_malformed_traj": False,
                        "violations": {},
                        "raw_task_reward": 0.0,
                        "gated_reward": 0.0,
                        "gate_triggered": False,
                        "any_turn_truncated": False,
                        "truncated_turn_count": 0,
                        "empty_param_turns": 0,
                        "truncated_heredoc_turns": 0,
                        "think_proto_tag_turns": 1,
                    },
                },
            ),
            _make_state(
                rollout_id=2,
                group_id=2,
                reward_score=1.0,
                extra_fields={
                    "tool_protocol": {
                        "family": "qwen3_5",
                        "audited_turns": 3,
                        "malformed_turns": 1,
                        "session_malformed_turns": 1,
                        "is_malformed_traj": True,
                        "violations": {"unclosed_tool_call": 1, "unknown_function": 2},
                        "raw_task_reward": 1.0,
                        "gated_reward": 1.0,  # 模拟门控关闭下的畸形拿满分样本
                        "gate_triggered": False,
                        "any_turn_truncated": False,
                        "truncated_turn_count": 0,
                        "empty_param_turns": 0,
                        "truncated_heredoc_turns": 0,
                        "think_proto_tag_turns": 1,
                    },
                },
            ),
            _make_state(
                rollout_id=3,
                group_id=2,
                reward_score=0.0,
                extra_fields={
                    "tool_protocol": {
                        "family": "qwen3_5",
                        "audited_turns": 1,
                        "malformed_turns": 0,
                        "session_malformed_turns": 0,
                        "is_malformed_traj": False,
                        "violations": {},
                        "raw_task_reward": 0.0,
                        "gated_reward": 0.0,
                        "gate_triggered": False,
                        "any_turn_truncated": False,
                        "truncated_turn_count": 0,
                        "empty_param_turns": 0,
                        "truncated_heredoc_turns": 0,
                        "think_proto_tag_turns": 0,
                    },
                },
            ),
        ]

        scalars = TrainingController._tool_protocol_scalars(states)
        # J-19 Rollout 指标（total audited_turns=8, stats_count=4）
        assert scalars["tool_protocol/malformed_turn_rate"] == pytest.approx(2.0 / 8.0)
        assert scalars["tool_protocol/malformed_traj_rate"] == pytest.approx(2.0 / 4.0)
        assert scalars["tool_protocol/malformed_reward1_count"] == pytest.approx(1.0)
        assert scalars["tool_protocol/gate_zero_var_group_ratio"] == pytest.approx(0.5)
        assert scalars["tool_protocol/trunc_hd_rate"] == pytest.approx(1.0 / 8.0)
        assert scalars["tool_protocol/empty_cmd_rate"] == pytest.approx(1.0 / 8.0)
        assert scalars["tool_protocol/pm_in_think_rate"] == pytest.approx(2.0 / 8.0)
        assert scalars["tool_protocol/any_turn_truncated_rate"] == pytest.approx(1.0 / 4.0)
        assert scalars["tool_protocol/violations/unclosed_tool_call"] == pytest.approx(2.0)
        assert scalars["tool_protocol/violations/unknown_function"] == pytest.approx(2.0)
        # GLM 协议指标同批共存、零覆盖
        assert scalars["tool_protocol/audited_tokens"] == pytest.approx(10.0)
        assert scalars["tool_protocol/student_error_ratio"] == pytest.approx(0.2)
        assert scalars["tool_protocol/error_tokens/missing_required"] == pytest.approx(2.0)

    def test_merge_rollout_is_metrics_empty_and_post_mask_valid(self) -> None:
        # 空列表早退、非分布式直调，且 mismatch/post_mask_valid=False 仅排除 post_mask 键的分母与极值。
        # 示例:
        #   Pack 0 (valid=T, post=T): pre=0.4, post_mask_mean=0.2, post_mask_max=1.5, post_mask_min=0.5
        #   Pack 1 (valid=T, post=F): pre=0.8, post_mask_*=±999 (仅排除 post_mask 键)
        #   Pack 2 (valid=F, post=F): 全部排除
        #   => pre=0.6, post_mask_mean=0.2, post_mask_max=1.5, post_mask_min=0.5
        assert merge_rollout_is_metrics([], device="cpu") == {}

        packs = [
            {
                "mismatch/valid": True,
                "mismatch/post_mask_valid": True,
                "mismatch/kl": 0.4,
                "mismatch/post_mask_kl": 0.2,
                "mismatch/post_mask_max": 1.5,
                "mismatch/post_mask_min": 0.5,
            },
            {
                "mismatch/valid": True,
                "mismatch/post_mask_valid": False,
                "mismatch/kl": 0.8,
                "mismatch/post_mask_kl": 999.0,
                "mismatch/post_mask_max": 999.0,
                "mismatch/post_mask_min": -999.0,
            },
            {
                "mismatch/valid": False,
                "mismatch/post_mask_valid": False,
                "mismatch/kl": 888.0,
                "mismatch/post_mask_kl": 888.0,
                "mismatch/post_mask_max": 888.0,
                "mismatch/post_mask_min": -888.0,
            },
        ]
        merged = merge_rollout_is_metrics(packs, device="cpu")
        assert "mismatch/valid" not in merged
        assert "mismatch/post_mask_valid" not in merged
        assert merged["mismatch/kl"] == pytest.approx(0.6)
        assert merged["mismatch/post_mask_kl"] == pytest.approx(0.2)
        assert merged["mismatch/post_mask_max"] == pytest.approx(1.5)
        assert merged["mismatch/post_mask_min"] == pytest.approx(0.5)

        # 全空 post_mask 回填 0.0，绝不泄漏 ±inf。
        all_empty_post = [
            {
                "mismatch/valid": True,
                "mismatch/post_mask_valid": False,
                "mismatch/kl": 0.3,
                "mismatch/post_mask_kl": 5.0,
                "mismatch/post_mask_max": 5.0,
                "mismatch/post_mask_min": -5.0,
            }
        ]
        merged_empty = merge_rollout_is_metrics(all_empty_post, device="cpu")
        assert merged_empty["mismatch/kl"] == pytest.approx(0.3)
        assert merged_empty["mismatch/post_mask_kl"] == pytest.approx(0.0)
        assert merged_empty["mismatch/post_mask_max"] == pytest.approx(0.0)
        assert merged_empty["mismatch/post_mask_min"] == pytest.approx(0.0)


_E2E_BASH_AND_EDIT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["old_string", "new_string"],
            },
        },
    },
]


class _LinearHeadActorEngine:
    """Deterministic CPU linear-head engine for full ActorWorker Stage 1 -> Stage 4 E2E tests."""

    def __init__(self, vocab_size: int, hidden_dim: int = 16, lr: float = 1e-2) -> None:
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.model = SimpleNamespace(compile_cfg=None)
        gen = torch.Generator().manual_seed(2026)
        self.embed = torch.randn(vocab_size, hidden_dim, generator=gen) * 0.1
        self.head = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.randn(vocab_size, hidden_dim, generator=gen) * 0.1)
        self.optimizer = torch.optim.SGD(self.head.parameters(), lr=lr)
        self.last_loss: float | None = None
        self.last_weight_grad: torch.Tensor | None = None
        self.forward_only_calls = 0
        self.train_step_calls = 0

    def _hidden(self, seq_ctx, *, requires_grad: bool = False) -> torch.Tensor:
        ids = seq_ctx.input_ids.clamp(min=0, max=self.vocab_size - 1)
        return self.embed[ids].detach().requires_grad_(requires_grad)

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self) -> None:
        pass

    def forward_only(self, *, seq_ctx, loss_ctx):
        self.forward_only_calls += 1
        with torch.no_grad():
            logits = self.head(self._hidden(seq_ctx))
            labels = loss_ctx.loss_kwargs.shifted_labels
            out = gather_logprobs(logits, labels)
            return {"loss": out.masked_fill(labels.eq(-100), 0.0)}

    def train_step(self, *, data_batches):
        self.train_step_calls += 1
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        extra_info = None
        for item in data_batches:
            ctx = item["loss_ctx"]["lm"]
            hidden = self._hidden(item["seq_ctx"], requires_grad=True)
            loss, (_, extra_info) = ctx.forward(hidden, self.head.weight)
            loss.backward()
            total += float(loss.detach())
        self.last_loss = total
        self.last_weight_grad = None if self.head.weight.grad is None else self.head.weight.grad.detach().clone()
        return {"total_loss": total, "logs_info": {"reduced_llm_loss": total}, "extra_info": extra_info}

    def clip_grad_norm(self) -> torch.Tensor:
        grad = self.head.weight.grad
        return torch.tensor(0.0) if grad is None else grad.norm().detach()

    def step_optimizer(self, grad_norm) -> bool:
        self.optimizer.step()
        return True


class _LocalTrainingWorkerProxy:
    """Thin Ray-RPC proxy wiring real TrainingController.fit() to real TrainBatch and ActorWorker."""

    def __init__(self, actor: ActorWorker, worker_cfg: Any) -> None:
        self.actor = actor
        self.worker_cfg = worker_cfg
        self.batch: TrainBatch | None = None
        self.seen_batch_attr: dict[str, Any] | None = None
        self.seen_advantages: list[float] | None = None

    @staticmethod
    def _remote(fn):
        return SimpleNamespace(remote=fn)

    @property
    def get_worker_cfg(self):
        return self._remote(lambda: self.worker_cfg)

    @property
    def get_data_replicate_size(self):
        return self._remote(lambda: 1)

    @property
    def load_train_batch(self):
        def _load(rollout_item_refs, rank_plan, batch_attr):
            states = ray.get(rollout_item_refs[0])
            self.seen_batch_attr = dict(batch_attr)
            self.batch = TrainBatch(
                states,
                rank_plan,
                batch_attr,
                DistillationTrainerAdapter(None),
                pack_max_length=self.worker_cfg.pack_max_length,
                model_cfg=self.worker_cfg.model_cfg,
                teacher_loss_keys=self.actor.teacher_loss_keys(),
                distillation_config=None,
            )

        return self._remote(_load)

    @property
    def set_advantages(self):
        def _set(payload):
            assert self.batch is not None
            self.seen_advantages = list(payload)
            self.batch.set_advantages(payload)

        return self._remote(_set)

    @property
    def set_residency(self):
        return self._remote(lambda _model_role, _opt_role: None)

    @property
    def actor_fit(self):
        def _fit():
            assert self.batch is not None
            return self.actor.fit(self.batch)

        return self._remote(_fit)

    @property
    def release_train_batch(self):
        def _release():
            if self.batch is not None:
                self.batch.close()
                self.batch = None

        return self._remote(_release)


def _read_model_request_events(obs_dir: Path, session_id: str) -> list[dict[str, Any]]:
    files = sorted(obs_dir.glob("events.*.jsonl"))
    assert files, f"expected observation journals under {obs_dir}"
    events: list[dict[str, Any]] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") == "model_request" and record.get("session_id") == session_id:
                events.append(record.get("data") or {})
    return events


class TestEndToEndSessionServerToTrainStep:
    """P0→P1→J-19 全链路 CPU 闭环：真实 HTTP SessionServer → 导出/门控 → TrainingController/ActorWorker/GRPO。"""

    def test_e2e_session_server_export_gate_train_step(self, tmp_path: Path) -> None:
        # 全链路验证在线 enforce 剥离与结算、离线 I7 导出与 hard_zero 门控，以及 J-19 Exp-B 前反向与标量合入。
        # 示例:
        #   group_id=1: sid-clean-pos(Edit 多参, raw=1.0), sid-clean-neg(bash, raw=0.0), sid-malformed(未闭合<tool_call>+length, raw=1.0)
        #   在线 enforce: sid-malformed 返 HTTP 200 剥离 tool_calls -> finish_reason="stop", "[PROTOCOL_VIOLATION]", 附 X-XTuner-Protocol-Violation 且 trace_committed=True
        #   离线导出+门控: I7 四桶守恒且畸形截断轮留 sup 桶; hard_zero 将 sid-malformed 归零 -> 组奖励 [1.0, 0.0, 0.0] -> 优势 [+2/3, -1/3, -1/3]
        #   训练闭环: Actor Stage 1(KPop IS+_ProtoPolicyStats) -> Stage 4(GRPO+Huber floor 反传) 梯度非零、边界净优势归零且 all_scalars 无已裁撤旧键
        obs_dir = tmp_path / "obs"

        async def _run_online_and_export() -> tuple[list[RolloutState], int]:
            tokenizer_dir = make_tokenizer_dir(tmp_path, style="qwen3_5")
            backend = FakeBackend()
            await backend.start()
            ray_boundary = FakeRayBoundary().install()
            monkeypatch = pytest.MonkeyPatch()
            server: SessionServer | None = None
            client: aiohttp.ClientSession | None = None
            try:
                store_cls = RolloutTraceStore.__ray_metadata__.modified_class
                store = LocalRayStoreProxy(store_cls())
                monkeypatch.setattr(session_server_module, "get_store", lambda matcher=None: store)
                port = _find_free_port()
                server = SessionServer(
                    worker_base_url=backend.url,
                    tokenizer_path=tokenizer_dir,
                    host="127.0.0.1",
                    port=port,
                    request_timeout=5.0,
                    cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                        wait_timeout=30.0,
                        freeze_timeout=10.0,
                        drain_timeout=10.0,
                    ),
                    observation_dir=str(obs_dir),
                    run_id="e2e-j19",
                    tool_protocol_enforcement="enforce",
                    tool_protocol_family="qwen3_5",
                )
                await server.start()
                assert server.request_gate is not None
                await server.request_gate.seal(1)
                await server.request_gate.install_version(1, 0)
                await server.request_gate.reopen(1)
                client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))

                tok = server.tokenizer
                # make_tokenizer_dir 词表存在未占用 ID 空洞，需按最大 token ID + 1 确定词表维数。
                vocab_size = max(tok.get_vocab().values()) + 1
                base_lp = -math.log(vocab_size)

                clean_pos_text = (
                    "</think>\n<tool_call>\n<function=Edit>\n"
                    "<parameter=old_string>\nfoo\n</parameter>\n"
                    "<parameter=new_string>\nbar\n</parameter>\n"
                    "</function>\n</tool_call>"
                )
                clean_neg_text = (
                    "</think>\n<tool_call>\n<function=bash>\n"
                    "<parameter=command>\nls\n</parameter>\n"
                    "</function>\n</tool_call>"
                )
                malformed_text = "</think>\n<tool_call>\n<function=bash>\n"

                clean_pos_ids = tok.encode(clean_pos_text, add_special_tokens=False)
                clean_neg_ids = tok.encode(clean_neg_text, add_special_tokens=False)
                malformed_ids = tok.encode(malformed_text, add_special_tokens=False)

                # 在 sid-clean-pos 的一个 VALID_PROTO 骨架 token 上注入大偏差 rollout_lp 以触发真实 KPop IS 掩码，
                # 其余 token 与确定性 CPU 线性头初始 logprob 对齐，保持在 (0.5, 2.0) 阈值内。
                clean_pos_lps = [base_lp] * len(clean_pos_ids)
                tool_open_idx = clean_pos_ids.index(tok.convert_tokens_to_ids("<tool_call>"))
                clean_pos_lps[tool_open_idx + 1] = -0.1
                clean_neg_lps = [base_lp] * len(clean_neg_ids)
                malformed_lps = [base_lp] * len(malformed_ids)

                edit_tool_calls = [
                    {
                        "id": "call_edit_1",
                        "type": "function",
                        "function": {"name": "Edit", "arguments": '{"old_string": "foo", "new_string": "bar"}'},
                    }
                ]
                bash_tool_calls = [
                    {
                        "id": "call_bash_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                    }
                ]
                backend.enqueue(
                    FakeBackend.openai_reply(
                        "",
                        output_ids=clean_pos_ids,
                        logprobs=clean_pos_lps,
                        finish_reason="tool_calls",
                        tool_calls=edit_tool_calls,
                    )
                )
                backend.enqueue(
                    FakeBackend.openai_reply(
                        "",
                        output_ids=clean_neg_ids,
                        logprobs=clean_neg_lps,
                        finish_reason="tool_calls",
                        tool_calls=bash_tool_calls,
                    )
                )
                backend.enqueue(
                    FakeBackend.openai_reply(
                        "",
                        output_ids=malformed_ids,
                        logprobs=malformed_lps,
                        finish_reason="length",
                        tool_calls=bash_tool_calls,
                    )
                )

                async def _post_chat(sid: str, prompt: str) -> tuple[int, dict[str, Any], Any]:
                    payload = {
                        "session_id": sid,
                        "messages": [{"role": "user", "content": prompt}],
                        "tools": _E2E_BASH_AND_EDIT_TOOLS,
                    }
                    async with client.post(f"{server.url}/v1/chat/completions", json=payload) as resp:
                        return resp.status, await resp.json(), resp.headers

                # 1) 在线层：通过真实本地 HTTP SessionServer 发送同组 3 条会话。
                st_pos, body_pos, hdr_pos = await _post_chat("sid-clean-pos", "edit foo to bar")
                assert st_pos == 200
                assert "X-XTuner-Protocol-Violation" not in hdr_pos
                assert body_pos["choices"][0]["finish_reason"] == "tool_calls"
                assert body_pos["choices"][0]["message"]["tool_calls"] == edit_tool_calls
                assert body_pos["id"] != "chatcmpl-fake-backend"

                st_neg, body_neg, hdr_neg = await _post_chat("sid-clean-neg", "list files")
                assert st_neg == 200
                assert "X-XTuner-Protocol-Violation" not in hdr_neg
                assert body_neg["choices"][0]["finish_reason"] == "tool_calls"
                assert body_neg["id"] != "chatcmpl-fake-backend"

                st_mal, body_mal, hdr_mal = await _post_chat("sid-malformed", "run bash command")
                assert st_mal == 200
                mal_msg = body_mal["choices"][0]["message"]
                assert "tool_calls" not in mal_msg
                assert "function_call" not in mal_msg
                assert mal_msg["content"] == "[PROTOCOL_VIOLATION]"
                assert body_mal["choices"][0]["finish_reason"] == "stop"
                assert body_mal["id"] != "chatcmpl-fake-backend"
                assert hdr_mal.get("X-XTuner-Protocol-Violation")
                assert not any("halt" in k.lower() for k in hdr_mal)
                assert not any(k.startswith("_xt_protocol") for k in body_mal)

                # RequestGate 对 3 条会话（含畸形截断会话）全部完成 trace_committed 结算。
                for sid in ("sid-clean-pos", "sid-clean-neg", "sid-malformed"):
                    await server.request_gate.finish_agent_session(sid, timeout=5.0)
                    store.impl.finalize_session(sid)
                    events = _read_model_request_events(obs_dir, sid)
                    assert len(events) == 1
                    assert events[0]["http_status"] == 200
                    assert events[0]["backend_ended"] is True
                    assert events[0]["trace_committed"] is True

                gate_snap = server.request_gate.snapshot()
                assert gate_snap["active"] == []
                assert gate_snap["failures"] == {}
                assert gate_snap["pending_backend"] == {}

                # 2) 离线导出与硬零奖励门控层：真实 RolloutTraceStore + materialize_training_segments。
                session_specs = (
                    ("sid-clean-pos", body_pos["id"], 1.0, 101, 1, clean_pos_ids),
                    ("sid-clean-neg", body_neg["id"], 0.0, 102, 2, clean_neg_ids),
                    ("sid-malformed", body_mal["id"], 1.0, 103, 3, malformed_ids),
                )
                group_states: list[RolloutState] = []
                for sid, req_id, raw_score, int_sid, rollout_id, comp_ids in session_specs:
                    traces, stats = store.impl.export_session(
                        sid,
                        [req_id],
                        mask_truncated_turns=True,
                        mask_truncated_turns_skip_malformed=True,
                        return_stats=True,
                    )
                    assert isinstance(traces, list) and len(traces) == 1
                    # I7 四桶守恒：obs == sup + tm + rb + ua，且 ua == 0。
                    assert stats["unpromoted_ancestor_tokens"] == 0
                    assert stats["observed_generated_tokens"] == (
                        stats["supervised_tokens"]
                        + stats["truncated_masked_tokens"]
                        + stats["rollback_dropped_tokens"]
                        + stats["unpromoted_ancestor_tokens"]
                    )
                    trace = traces[0]
                    if sid == "sid-malformed":
                        # 畸形截断轮在 skip_malformed=True 下留在 sup 桶，未全置 -100，保留 MALFORMED_PROTO 供负优势惩罚。
                        assert stats["supervised_tokens"] == len(comp_ids)
                        assert stats["truncated_masked_tokens"] == 0
                        assert any(lbl != -100 for lbl in trace["labels"])
                        assert MALFORMED_PROTO in trace["proto_token_class"]
                    else:
                        assert stats["supervised_tokens"] == len(comp_ids)
                        assert stats["truncated_masked_tokens"] == 0
                        assert VALID_PROTO in trace["proto_token_class"]
                        assert VALID_BOUNDARY in trace["proto_token_class"]
                        assert MALFORMED_PROTO not in trace["proto_token_class"]

                    source = RolloutState(
                        message=[],
                        group_id=1,
                        rollout_id=rollout_id,
                        session_id=int_sid,
                    )
                    parts = materialize_training_segments(
                        source,
                        traces,
                        score=raw_score,
                        terminal="Complete",
                        pack=2048,
                        tool_protocol_family="qwen3_5",
                        tool_protocol_reward_gate="hard_zero",
                        tool_protocol_malformed_reward=0.0,
                    )
                    assert isinstance(parts, list) and len(parts) == 1
                    parts[0].validate_training()
                    group_states.append(parts[0])

                state_pos, state_neg, state_mal = group_states
                assert state_pos.reward == {"score": 1.0} and state_pos.proto_is_clean_traj is True
                assert state_neg.reward == {"score": 0.0} and state_neg.proto_is_clean_traj is True
                assert state_mal.reward == {"score": 0.0} and state_mal.proto_is_clean_traj is False
                assert state_mal.extra_fields["tool_protocol"]["raw_task_reward"] == 1.0
                assert state_mal.extra_fields["tool_protocol"]["gated_reward"] == 0.0
                assert state_mal.extra_fields["tool_protocol"]["gate_triggered"] is True
                assert [cast(dict[str, float], s.reward)["score"] for s in group_states] == [1.0, 0.0, 0.0]
                return group_states, vocab_size
            finally:
                if client is not None:
                    await client.close()
                if server is not None:
                    await server.stop()
                await backend.close()
                monkeypatch.undo()
                ray_boundary.uninstall()

        group_states, vocab_size = asyncio.run(_run_online_and_export())

        # 3) 训练层：真实 TrainingController + TrainBatch/PackSpec + ActorWorker(Stage 1->4) + GRPOLossContext + rl_trainer 标量合入。
        dist.init_process_group(
            "gloo",
            init_method=(tmp_path / "e2e_gloo").as_uri(),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=45),
        )
        try:
            data_mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "sp"))
            loss_cfg = _j19_loss_cfg(
                use_kl_loss=False,
                kl_pre_is_mask=True,
                proto_skeleton_pg_scale=0.0,
                proto_floor_coef=0.20,
                proto_floor_logprob=-0.01,
                proto_floor_delta=0.05,
                forbid_malformed_proto_pos_adv=True,
                balance_proto_boundary_adv=True,
                rollout_is=RolloutImportanceSampling(
                    rollout_is_mode="mask",
                    rollout_is_threshold=(2.0, 0.5),
                    rollout_is_mask_threshold=(2.0, 0.5),
                ),
            )
            pack_max_length = sum(int(state.num_tokens or 0) for state in group_states) + 16
            engine = _LinearHeadActorEngine(vocab_size=vocab_size, hidden_dim=16, lr=1e-2)
            weight_before = engine.head.weight.detach().clone()
            actor, worker_cfg, mock_build_ref = _build_test_actor_worker(
                loss_cfg,
                engine=engine,
                data_mesh=data_mesh,
                logger_name="test_e2e_j19_actor",
                pack_max_length=pack_max_length,
            )
            assert actor._has_ref is False
            mock_build_ref.assert_not_called()

            proxy = _LocalTrainingWorkerProxy(actor, worker_cfg)
            controller = TrainingController(
                workers=cast(Any, [proxy]),
                advantage_estimator=GRPOAdvantageConfig(normalize_by_std=False).build(),
            )
            with (
                patch("ray.get", side_effect=lambda value, timeout=None: value),
                patch("ray.put", side_effect=lambda value: value),
                patch(
                    "xtuner.v1.rl.trainer.role_worker.DEVICE_MODULE",
                    SimpleNamespace(reset_peak_memory_stats=lambda: None),
                ),
                patch("xtuner.v1.rl.trainer.role_worker.DEVICE", "cpu"),
                patch("xtuner.v1.rl.trainer.role_worker.get_device_memory_stats", return_value={}),
            ):
                workers_log_item, data_info = controller.fit(
                    [group_states],
                    pack_max_length=pack_max_length,
                    rollout_idx=1,
                )
        finally:
            dist.destroy_process_group()

        # 组优势 [+2/3, -1/3, -1/3]、全局 pack_loss_keys 与前反向梯度/参数更新全部闭环。
        assert proxy.seen_advantages == pytest.approx([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], abs=1e-6)
        assert proxy.seen_batch_attr is not None
        assert {
            "rollout_logprobs",
            "proto_token_class",
            "proto_clean_mask",
            "proto_boundary_adv_scale",
        } <= set(proxy.seen_batch_attr["pack_loss_keys"])
        assert 0.0 < group_states[0].proto_boundary_adv_scale < 1.0
        assert engine.forward_only_calls == 1
        assert engine.train_step_calls == 1
        assert engine.last_loss is not None and math.isfinite(engine.last_loss)
        assert engine.last_weight_grad is not None and torch.isfinite(engine.last_weight_grad).all()
        assert engine.last_weight_grad.abs().sum().item() > 0.0
        assert not torch.allclose(engine.head.weight, weight_before)

        # Controller data_info 与 Actor Stage 1 tool_protocol_metrics 断言。
        assert data_info["tool_protocol/malformed_reward1_count"] == 0.0
        assert data_info["tool_protocol/malformed_traj_rate"] == pytest.approx(1.0 / 3.0)
        assert data_info["tool_protocol/malformed_turn_rate"] == pytest.approx(1.0 / 3.0)
        assert data_info["tool_protocol/gate_zero_var_group_ratio"] == 0.0

        assert len(workers_log_item) == 1
        assert "tool_protocol_metrics" in workers_log_item[0]
        proto_metrics = workers_log_item[0]["tool_protocol_metrics"]
        assert proto_metrics["tool_protocol/vp_boundary_raw_net_adv_sum"] > 0.0
        assert proto_metrics["tool_protocol/vp_boundary_pg_net_adv_sum"] == pytest.approx(0.0, abs=1e-5)
        assert proto_metrics["tool_protocol/vp_skeleton_floor_loss"] >= 0.0
        assert proto_metrics["tool_protocol/vp_skeleton_floor_loss"] > 0.0
        assert proto_metrics["tool_protocol/kpop_dropped_ratio_valid_proto"] > 0.0

        # 经 BaseRLTrainer._log_step 合入 all_scalars 后路径完整且不含任何已裁撤旧指标名。
        recorded_scalars: list[dict[str, float]] = []
        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer.__dict__.update(
            _benchmark_training_samples=0,
            _benchmark_training_tokens=0,
            _display_all_workers_log=False,
            _total_train_steps=10,
            _distillation=SimpleNamespace(
                timing_scalars=lambda items: {},
                metric_scalars=lambda metrics: {},
            ),
            _exp_tracker=SimpleNamespace(
                add_scalars=lambda *, tag_scalar_dict, global_step: recorded_scalars.append(dict(tag_scalar_dict))
            ),
            logger=logging.getLogger("test_e2e_rl_trainer_log"),
        )
        with (
            patch.object(trainer, "_compute_benchmark_metrics", return_value=None),
            patch.object(trainer, "_log_mini_batch_metrics", return_value=None),
            patch("xtuner.v1.train.rl_trainer.log_memory_event"),
        ):
            trainer._log_step(
                train_step=1,
                train_info={"data_info": data_info, "workers_log_item": workers_log_item},
                eval_info={},
                produce_result=ProduceBatchResult(rollout_states=[]),
                step_timer_dict={},
            )

        assert len(recorded_scalars) == 1
        all_scalars = recorded_scalars[0]
        assert all_scalars["response/tool_protocol/malformed_reward1_count"] == 0.0
        assert all_scalars["response/tool_protocol/malformed_traj_rate"] == pytest.approx(1.0 / 3.0)
        assert all_scalars["tool_protocol/vp_boundary_pg_net_adv_sum"] == pytest.approx(0.0, abs=1e-5)
        assert all_scalars["tool_protocol/vp_skeleton_floor_loss"] >= 0.0

        expected_actor_tp_keys = {
            "tool_protocol/vp_skeleton_mlp",
            "tool_protocol/valid_proto_min_logprob",
            "tool_protocol/vp_boundary_mlp",
            "tool_protocol/vp_boundary_raw_net_adv_sum",
            "tool_protocol/vp_boundary_pg_net_adv_sum",
            "tool_protocol/vp_skeleton_floor_active_ratio",
            "tool_protocol/vp_skeleton_floor_loss",
            "tool_protocol/kpop_dropped_ratio_valid_proto",
            "tool_protocol/kpop_dropped_ratio_malformed_proto",
        }
        assert {k for k in all_scalars if k.startswith("tool_protocol/")} == expected_actor_tp_keys
        expected_resp_tp_keys = {
            "response/tool_protocol/malformed_turn_rate",
            "response/tool_protocol/malformed_traj_rate",
            "response/tool_protocol/malformed_reward1_count",
            "response/tool_protocol/gate_zero_var_group_ratio",
            "response/tool_protocol/trunc_hd_rate",
            "response/tool_protocol/empty_cmd_rate",
            "response/tool_protocol/pm_in_think_rate",
            "response/tool_protocol/any_turn_truncated_rate",
        }
        resp_tp_keys = {k for k in all_scalars if k.startswith("response/tool_protocol/")}
        assert expected_resp_tp_keys <= resp_tp_keys
        assert any(k.startswith("response/tool_protocol/violations/") for k in resp_tp_keys)
        assert not any(
            k.endswith(("_ce_loss", "_ce_tokens", "_mean_logprob")) or "halt" in k.lower() for k in all_scalars
        )
