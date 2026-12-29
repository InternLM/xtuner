"""RL trainer tree-packing integration gates (CPU).

Exercises the real upstream producer seam:
``RolloutState.set_training_fields`` -> ``validate_train_group`` ->
``TrainingController._build_pack_plan`` -> ``TrainBatch.pack`` / ``PackSpec`` ->
``GRPOLossConfig`` / ``LogProbConfig`` / token-level ``compute_rollout_is``.

Covers the orthogonal matrix (single sample, no-sharing fallback, GRPO G=8, multi-branch
agent tree with claimed masks, fully masked sample, empty placeholder pack) x
(no R3, R3 with Ray ObjectRefs / multi-turn list refs and deterministic padding, token rollout_is, SP=4 split)
and every fail-fast boundary guard (critic, sequence rollout_is, 3D MRoPE/VLM, MTP,
distillation, RL multi-owner conflict auto-splitting).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch
from torch.nn.attention.flex_attention import create_block_mask as torch_create_block_mask

from xtuner.v1.config import AdamWConfig, FSDPConfig
from xtuner.v1.config.optim import LRConfig
from xtuner.v1.data_proto.rl_data import RolloutState, Status, validate_train_group
from xtuner.v1.loss.rl_loss import LogProbConfig, LogProbContext
from xtuner.v1.model.dense.qwen3 import Qwen3DenseConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.tree_packing import pack_samples_to_tree
from xtuner.v1.rl.distillation import DistillationConfig, RolloutTeacherConfig
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.rollout.utils import compute_route_block_hashes
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan, RLDataPacker, TreePackSample
from xtuner.v1.rl.trainer.train_batch import PackSpec, ReadyPack, TrainBatch
from xtuner.v1.rl.trainer.worker import WorkerConfig, validate_tree_packing_worker_config


IGNORE_IDX = -100
MODEL_CFG = SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2)
NUM_LAYERS, TOPK, N_EXPERTS = 2, 2, 8


class _RouteStore:
    """Deterministic stand-in for Ray's object store matching #2448 routed-experts tests."""

    def __init__(self) -> None:
        self._arrays: dict[ray.ObjectRef, np.ndarray] = {}

    def put(self, array: np.ndarray) -> ray.ObjectRef:
        ref = ray.ObjectRef.from_random()
        self._arrays[ref] = array
        return ref

    def get(self, refs):
        if isinstance(refs, list):
            return [self._arrays[ref] for ref in refs]
        return self._arrays[refs]


_ROUTE_STORE = _RouteStore()


@pytest.fixture(autouse=True)
def _patch_route_ray_get(monkeypatch):
    monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", _ROUTE_STORE.get)


def _cpu_spec(
    *,
    need_routed_experts: bool = False,
    offload_rollout_routed_experts: bool = False,
    loss_keys: tuple[str, ...] | None = None,
    sp_mesh=None,
    device: str = "cpu",
) -> PackSpec:
    return PackSpec(
        need_visual=False,
        need_routed_experts=need_routed_experts,
        offload_rollout_routed_experts=offload_rollout_routed_experts,
        loss_keys=loss_keys,
        sp_mesh=sp_mesh,
        device=device,
    )


def _distillation_adapter():
    from xtuner.v1.rl.distillation import DistillationTrainerAdapter

    return DistillationTrainerAdapter(None)


def _policy_cfg(**kwargs) -> GRPOLossConfig:
    policy = {"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2, "clip_ratio_c": 3.0}
    return GRPOLossConfig(policy_loss_cfg=policy, mode="eager", **kwargs)


def _worker_snapshot(
    *,
    strategy: str = "tree",
    pack_max_length: int = 128,
    optimizer_steps: int = 1,
    loss_cfg=None,
    model_cfg=None,
    **overrides,
):
    values = {
        "optimizer_steps": optimizer_steps,
        "pack_strategy": strategy,
        "pack_seed": None,
        "pack_extra_buffer_size": 1000,
        "critic_cfg": None,
        "distillation_config": None,
        "train_teacher_manager_config": None,
        "model_cfg": model_cfg or MODEL_CFG,
        "loss_cfg": loss_cfg or _policy_cfg(),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _make_state(
    uid: int,
    *,
    prompt_ids: list[int],
    response_ids: list[int],
    labels: list[int],
    logprobs: list[float] | None = None,
    routed_experts=None,
    tokens: list[int] | None = None,
    group_id: int | None = 0,
    position_ids=None,
    mm_info=None,
):
    input_ids = list(tokens) if tokens is not None else list(prompt_ids) + list(response_ids)
    if len(labels) != len(input_ids):
        raise ValueError("labels must align with full input_ids")
    state = RolloutState(
        rollout_id=uid,
        group_id=group_id,
        message=[{"role": "user", "content": "prompt"}],
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response="resp",
        logprobs=logprobs,
        reward={"score": 1.0},
        status=Status.COMPLETED,
        finish_reason="stop",
        routed_experts=routed_experts,
        position_ids=position_ids,
        mm_info=mm_info,
        input_ids=input_ids,
        labels=labels,
    )
    state.response_model_steps = [1] * len(response_ids)
    state.set_training_fields(input_ids=input_ids, labels=labels, logprobs=logprobs)
    return state


def _r3_rows(tokens: list[int], *, offset: int = 0) -> np.ndarray:
    tok = np.asarray(tokens[:-1], dtype=np.int64)[:, None, None]
    depth = np.arange(len(tokens) - 1, dtype=np.int64)[:, None, None]
    layer = np.arange(NUM_LAYERS, dtype=np.int64)[None, :, None]
    j = np.arange(TOPK, dtype=np.int64)[None, None, :]
    return ((tok * 7 + depth * 3 + layer + j + offset) % N_EXPERTS).astype(np.int64)


def _make_grpo_states(*, n: int = 8, prompt_len: int = 8, resp_len: int = 4, with_r3: bool = False, logprobs=True):
    prompt = list(range(3, 3 + prompt_len))
    states = []
    for index in range(n):
        response = list(range(20 + index * resp_len, 20 + (index + 1) * resp_len))
        tokens = prompt + response
        labels = [IGNORE_IDX] * prompt_len + response
        lp = ([0.0] * prompt_len + [-0.1 * (j + 1) for j in range(resp_len)]) if logprobs else None
        state = _make_state(
            index,
            prompt_ids=prompt,
            response_ids=response,
            labels=labels,
            logprobs=lp,
            routed_experts=_ROUTE_STORE.put(_r3_rows(tokens)) if with_r3 else None,
            group_id=0,
        )
        states.append(state)
    validate_train_group(states, task_name="math")
    return states


AGENT_CORE = list(range(3, 14))  # prompt 3..8 (6), tool 9..10 (2), assistant a1 11..13 (3)
AGENT_BRANCHES = {
    0: {"tool1": [14, 15], "a2": [16, 17, 18]},
    1: {"tool1": [19, 20], "a2": [21, 22]},
}
AGENT_LEAVES = [
    (0, [23, 24], [25, 26]),
    (0, [27, 28], [29]),
    (1, [30, 31], [32, 33]),
    (1, [34, 35], [36]),
]


def _make_agent_states(*, with_r3: bool = False, logprobs=True):
    states = []
    claimed_tokens = {0: {8, 9, 10}, 1: set(), 2: set(), 3: set()}
    # Branches share a claimed a2 between their two leaves; only the first leaf owns it.
    for branch in (0, 1):
        leaf_ids = [idx for idx, (b, _, _) in enumerate(AGENT_LEAVES) if b == branch]
        owner = leaf_ids[0]
        a2_start = len(AGENT_CORE) + len(AGENT_BRANCHES[branch]["tool1"])
        claimed_tokens[owner].update(range(a2_start, a2_start + len(AGENT_BRANCHES[branch]["a2"])))
    for uid, (branch, tool2, a3) in enumerate(AGENT_LEAVES):
        response_prefix = AGENT_CORE + AGENT_BRANCHES[branch]["tool1"] + AGENT_BRANCHES[branch]["a2"]
        response_ids = tool2 + a3
        tokens = response_prefix + response_ids
        labels = [IGNORE_IDX] * len(tokens)
        for pos in claimed_tokens[uid]:
            labels[pos] = tokens[pos]
        tail_start = len(response_prefix) + len(tool2)
        for pos in range(tail_start, tail_start + len(a3)):
            labels[pos] = tokens[pos]
        lp = None
        if logprobs:
            lp = [0.0] * len(tokens)
            for pos in range(len(tokens)):
                if labels[pos] != IGNORE_IDX:
                    lp[pos] = -0.05 * (pos + 1)
        state = _make_state(
            uid,
            prompt_ids=AGENT_CORE,
            response_ids=response_ids,
            labels=labels,
            logprobs=lp,
            routed_experts=_ROUTE_STORE.put(_r3_rows(tokens)) if with_r3 else None,
            tokens=tokens,
            group_id=0,
        )
        states.append(state)
    validate_train_group(states, task_name="math")
    return states


def _make_tree_batch(
    states: list[RolloutState],
    *,
    pack_max_length: int = 128,
    advantages: list[float] | None = None,
    tree_packing: bool = True,
    strategy: str | None = None,
    pack_loss_keys: list[str] | None = None,
    optimizer_steps: int = 1,
    dp_size: int = 1,
):
    strategy = strategy or ("tree" if tree_packing else "legacy")
    controller = TrainingController(workers=[object()] * dp_size, has_critic=False)
    cfg = _worker_snapshot(strategy=strategy, pack_max_length=pack_max_length, optimizer_steps=optimizer_steps)
    with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
        plan = controller._build_pack_plan(states, pack_max_length, cfg, data_replicate_size=1)
    return plan, controller, cfg


def _local_batch(
    states: list[RolloutState],
    plan,
    *,
    rank: int = 0,
    pack_max_length: int = 128,
    advantages: list[float] | None = None,
    tree_packing: bool = True,
    pack_loss_keys: list[str] | None = None,
    model_cfg=None,
):
    rank_plan = plan.ranks[rank]
    local_states = [states[index] for index in rank_plan.global_indices]
    has_r3 = any(state.routed_experts is not None for state in local_states)
    if pack_loss_keys is None:
        pack_loss_keys = ["rollout_logprobs"] if any(state.logprobs is not None for state in local_states) else []
    attrs = {
        "rollout_idx": 0,
        "use_3d_position_ids": False,
        "pack_loss_keys": pack_loss_keys,
        "has_routed_experts": has_r3,
        "tree_packing": tree_packing,
    }
    batch = TrainBatch(
        local_states,
        rank_plan,
        attrs,
        _distillation_adapter(),
        pack_max_length=pack_max_length,
        model_cfg=model_cfg or MODEL_CFG,
        teacher_loss_keys=[],
        distillation_config=None,
    )
    if advantages is not None:
        batch.set_advantages([advantages[state.rollout_id] for state in local_states])
    return batch, rank_plan, local_states


def _linear_doc_block_mask(total: int, cu: torch.Tensor):
    doc_ids = torch.repeat_interleave(torch.arange(cu.numel() - 1), (cu[1:] - cu[:-1]).to(torch.long))
    # Packing padding segments are independent documents, but gather_logprobs ignores -100 labels.

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_ids[q_idx] == doc_ids[kv_idx])

    return torch_create_block_mask(mask_mod, 1, 1, total, total, device="cpu")


def _tiny_dense_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3DenseConfig(
        vocab_size=64,
        max_position_embeddings=512,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0),
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attn_impl="flex_attention",
        ),
        compile_cfg=False,
    )
    model = cfg.build()
    model.init_weights()
    return model


def _forward_seq_ctx(pack: ReadyPack, *, is_tree: bool):
    ctx = pack.seq_ctx
    if not is_tree or ctx.tree_meta is None:
        total = ctx.input_ids.shape[1]
        ctx.block_mask = _linear_doc_block_mask(total, ctx.cu_seq_lens_q)
    loss_cfg = LogProbConfig(mode="eager")
    loss_ctx = LogProbContext.build_batches(
        [loss_cfg.build({"shifted_labels": pack.loss_fields["shifted_labels"]}, device="cpu")]
    )[0]
    model = _tiny_dense_model()
    with torch.no_grad():
        out = model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})
    return out["loss"].detach()


def _assert_token_conservation(states: list[RolloutState], tree_pack: ReadyPack, linear_pack: ReadyPack) -> None:
    tree_fields = tree_pack.loss_fields
    lin_fields = linear_pack.loss_fields
    tree_labels = tree_fields["shifted_labels"]
    lin_labels = lin_fields["shifted_labels"]
    tree_sup = tree_labels != IGNORE_IDX
    lin_sup = lin_labels != IGNORE_IDX
    assert int(tree_sup.sum()) == int(lin_sup.sum())
    for key in ("advantages", "rollout_logprobs"):
        if tree_fields.get(key) is not None and lin_fields.get(key) is not None:
            assert abs(tree_fields[key][tree_sup].sum().item() - lin_fields[key][lin_sup].sum().item()) < 1e-4, key


# ---------------------------------------------------------------------------
# 1. Tree packer planning
# ---------------------------------------------------------------------------


class TestTreePackerPlan:
    def test_grpo_g8_plan_metrics_and_compression(self):
        states = _make_grpo_states()
        plan, controller, cfg = _make_tree_batch(states, pack_max_length=128)
        assert len(plan.ranks) == 1
        metrics = plan.metrics
        assert metrics["tree_pack_count"] == 1.0
        assert metrics["tree_linear_tokens"] == 88.0
        assert metrics["tree_packed_tokens"] == 39.0
        assert abs(metrics["tree_compression_ratio"] - 88.0 / 39.0) < 1e-6
        pack = plan.ranks[0].steps[0][0]
        assert sorted(pack) == list(range(8))

    def test_dp_balance_and_empty_slots_preserved(self):
        states = _make_grpo_states(n=2)
        plan, _, _ = _make_tree_batch(states, pack_max_length=128, dp_size=4, optimizer_steps=2)
        assert len(plan.ranks) == 4
        seen = [idx for rank in plan.ranks for step in rank.steps for pack in step for idx in pack]
        assert sorted(seen) == [0, 1]
        steps_per_rank = {len(rank.steps) for rank in plan.ranks}
        assert len(steps_per_rank) == 1
        num_steps = next(iter(steps_per_rank))
        for step_idx in range(num_steps):
            assert len({len(rank.steps[step_idx]) for rank in plan.ranks}) == 1

    def test_rl_dual_supervision_forks_instead_of_splitting_packs(self):
        prompt = [3, 4, 5, 6]
        leaves = [prompt + [10, 11, 12], prompt + [10, 11, 12]]
        states = []
        for uid, tokens in enumerate(leaves):
            labels = list(tokens)  # every shared token supervised by both samples -> forked siblings
            states.append(
                _make_state(uid, prompt_ids=prompt, response_ids=tokens[len(prompt) :], labels=labels, logprobs=None)
            )
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        packs = [pack for step in plan.ranks[0].steps for pack in step]
        assert len(packs) == 1
        assert sorted(packs[0]) == [0, 1]
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 12.0
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, tree_packing=True)
        full_pack = batch.pack(tuple(rank_plan.steps[0][0]), _cpu_spec())
        assert full_pack.loss_fields["shifted_labels"].shape == (1, 128)

    def test_qwen35_g8_shared_think_prefix_stays_one_tree_pack(self):
        prompt = list(range(3, 15))
        states = []
        for uid in range(8):
            response = [20, 21] + [200 + uid * 10 + j for j in range(4)]
            tokens = prompt + response
            labels = [IGNORE_IDX] * len(prompt) + response
            states.append(
                _make_state(
                    uid,
                    prompt_ids=prompt,
                    response_ids=response,
                    labels=labels,
                    logprobs=[0.0] * len(tokens),
                    group_id=0,
                )
            )
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 59.0
        linear_tokens = 8 * (len(prompt) + 6 - 1)
        assert abs(plan.metrics["tree_compression_ratio"] - linear_tokens / 59.0) < 1e-6
        assert plan.ranks[0].steps[0][0] == (0, 1, 2, 3, 4, 5, 6, 7)
        batch, rank_plan, _ = _local_batch(
            states, plan, pack_max_length=128, advantages=[float(idx) for idx in range(8)]
        )
        full_pack = batch.pack(tuple(rank_plan.steps[0][0]), _cpu_spec())
        ctx = full_pack.seq_ctx
        assert ctx.tree_meta is not None
        assert ctx.tree_meta.num_real_tokens == 59
        assert full_pack.loss_fields["shifted_labels"].shape == (1, 128)

    def test_two_stage_forest_lpt_merges_units_sharing_long_prompt_across_groups(self):
        prompt = list(range(3, 31))  # 28-token shared prompt across groups
        specs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        samples = []
        lengths = []
        for gid, leaf in specs:
            tail = list(range(5000 + gid * 100 + leaf * 10, 5000 + gid * 100 + leaf * 10 + 8))
            tokens = prompt + tail
            labels = [IGNORE_IDX] * len(prompt) + tail
            samples.append(
                TreePackSample(input_ids=tuple(tokens), labels=tuple(labels), group_id=gid)
            )
            lengths.append(len(tokens) - 1)
        packer = RLDataPacker(64, 1, 1, 1, pack_strategy="tree")
        plan = packer.plan(lengths, tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 59.0
        assert abs(plan.metrics["tree_compression_ratio"] - sum(lengths) / 59.0) < 1e-6
        packed = [idx for step in plan.ranks[0].steps for pack in step for idx in pack]
        assert sorted(packed) == [0, 1, 2, 3]
        for pack, planned_tokens in packer._last_tree_tokens.items():
            direct = pack_samples_to_tree(
                [torch.tensor(samples[i].input_ids, dtype=torch.long) for i in pack],
                [torch.tensor(samples[i].labels, dtype=torch.long) for i in pack],
                64,
                advantages_list=[0.1] * len(pack),
                loss_reduction="token",
            )
            assert direct.num_real_tokens == planned_tokens <= 64

        # Different prompts must stay in separate forest packs.
        other_prompt = list(range(700, 728))
        samples2 = list(samples)
        lengths2 = list(lengths)
        for leaf in range(2):
            tail = list(range(9000 + leaf * 10, 9000 + leaf * 10 + 8))
            tokens = other_prompt + tail
            labels = [IGNORE_IDX] * len(other_prompt) + tail
            samples2.append(TreePackSample(input_ids=tuple(tokens), labels=tuple(labels), group_id=2))
            lengths2.append(len(tokens) - 1)
        plan2 = packer.plan(lengths2, tree_samples=samples2)
        assert plan2.metrics["tree_pack_count"] == 2.0
        assert plan2.metrics["tree_packed_tokens"] == 59.0 + 43.0

    def test_prefix_affinity_keeps_groups_together(self):
        states = _make_grpo_states(n=4)
        samples = [
            TreePackSample(
                input_ids=tuple(state.input_ids),
                labels=tuple(state.labels),
                group_id=state.group_id,
                has_routed_experts=state.routed_experts is not None,
            )
            for state in states
        ]
        packer = RLDataPacker(128, 1, 1, 1, pack_strategy="tree")
        plan = packer.plan([state.num_tokens for state in states], tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.ranks[0].steps == (((0, 1, 2, 3),),)

    def test_tree_packer_virtual_root_prevents_node_id_collision(self):
        samples = [
            TreePackSample(input_ids=(1, 2, 3), labels=(IGNORE_IDX, IGNORE_IDX, IGNORE_IDX), group_id=0),
            TreePackSample(input_ids=(2, 3, 4), labels=(IGNORE_IDX, IGNORE_IDX, IGNORE_IDX), group_id=0),
        ]
        packer = RLDataPacker(3, 1, 1, 1, pack_strategy="tree")
        plan = packer.plan([2, 2], tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 2.0
        assert plan.metrics["tree_packed_tokens"] == 4.0

    def test_tree_packer_balances_dp_ranks_on_2d_load(self):
        specs = [(0, 12), (1, 10), (2, 8), (3, 6)]
        samples = []
        for gid, n_edges in specs:
            tokens = tuple(1000 * gid + i for i in range(n_edges + 1))
            samples.append(
                TreePackSample(input_ids=tokens, labels=tuple([IGNORE_IDX] * len(tokens)), group_id=gid)
            )
        packer = RLDataPacker(12, 2, 1, 1, pack_strategy="tree")
        plan = packer.plan([n_edges for _, n_edges in specs], tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 4.0
        assert plan.metrics["tree_packed_tokens"] == 36.0
        assert plan.ranks[0].global_indices == (0, 3)
        assert plan.ranks[1].global_indices == (1, 2)
        sizes = dict(specs)
        rank_loads = []
        for rank in plan.ranks:
            load = 0
            for step in rank.steps:
                for pack in step:
                    for local_index in pack:
                        load += sizes[rank.global_indices[local_index]]
            rank_loads.append(load)
        assert rank_loads == [18, 18]

    def test_tree_packer_balances_underfilled_single_wave_across_dp_ranks(self):
        # Four distinct groups (2 rollouts each, shared 20-token prompt + 8-token tail -> 35 tree edges/group,
        # total 140 <= pack_max_length=256). With dp_size=2, Stage 2 must spread them across both DP ranks
        # (70 + 70) instead of overloading DP0 with 140 and leaving DP1 on an empty dummy pack.
        samples = []
        lengths = []
        for gid in range(4):
            prompt = [1000 * (gid + 1) + i for i in range(20)]
            for leaf in range(2):
                tail = [50000 + gid * 100 + leaf * 20 + i for i in range(8)]
                tokens = tuple(prompt + tail)
                labels = tuple([IGNORE_IDX] * len(prompt) + tail)
                samples.append(TreePackSample(input_ids=tokens, labels=labels, group_id=gid))
                lengths.append(len(tokens) - 1)
        packer_dp2 = RLDataPacker(256, 2, 1, 1, pack_strategy="tree")
        plan_dp2 = packer_dp2.plan(lengths, tree_samples=samples)
        assert plan_dp2.metrics["tree_pack_count"] == 2.0
        assert plan_dp2.metrics["packing/num_packs"] == 2.0
        assert plan_dp2.metrics["tree_packed_tokens"] == 140.0
        # Zero empty dummy packs; both DP ranks get 2 groups (4 samples) with equal 70-token load.
        assert all(pack for rank in plan_dp2.ranks for step in rank.steps for pack in step)
        rank_tree_loads = [
            sum(
                packer_dp2._last_tree_tokens[tuple(rank.global_indices[i] for i in pack)]
                for step in rank.steps
                for pack in step
            )
            for rank in plan_dp2.ranks
        ]
        assert rank_tree_loads == [70, 70]

        # Single-DP rank keeps packing all 4 groups into 1 pack.
        packer_dp1 = RLDataPacker(256, 1, 1, 1, pack_strategy="tree")
        plan_dp1 = packer_dp1.plan(lengths, tree_samples=samples)
        assert plan_dp1.metrics["tree_pack_count"] == 1.0
        assert plan_dp1.metrics["tree_packed_tokens"] == 140.0

    def test_tree_packer_balances_skewed_two_pack_wave_across_dp_ranks(self):
        # Six distinct groups of 35 tree edges each (total 210, cap 150). Best-fit packs 140 + 70
        # (critical path 140); DP wave balancing spreads them evenly to 105 + 105 with the same 1 wave.
        samples = []
        lengths = []
        for gid in range(6):
            prompt = [2000 * (gid + 1) + i for i in range(20)]
            for leaf in range(2):
                tail = [60000 + gid * 100 + leaf * 20 + i for i in range(8)]
                tokens = tuple(prompt + tail)
                labels = tuple([IGNORE_IDX] * len(prompt) + tail)
                samples.append(TreePackSample(input_ids=tokens, labels=labels, group_id=gid))
                lengths.append(len(tokens) - 1)
        packer = RLDataPacker(150, 2, 1, 1, pack_strategy="tree")
        plan = packer.plan(lengths, tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 2.0
        assert plan.metrics["packing/num_packs"] == 2.0
        rank_tree_loads = [
            sum(
                packer._last_tree_tokens[tuple(rank.global_indices[i] for i in pack)]
                for step in rank.steps
                for pack in step
            )
            for rank in plan.ranks
        ]
        assert rank_tree_loads == [105, 105]

    def test_tree_packer_does_not_split_tree_pack_into_full_length_singleton_fallbacks(self):
        # Codex P1 regression: two same-group rollouts exceeding unit_cap=pack_max_length//3
        # form two singleton Stage-1 units (each 3007 tokens, capacity 8192). Splitting them
        # across DP=2 would turn one compact tree pack (3015 -> dynamic pad 3072 + 512 dummy)
        # into two full-length linear-fallback packs (8192 + 8192).
        prompt = [10 + (i % 500) for i in range(3000)]
        resp_a = [6000 + i for i in range(8)]
        resp_b = [7000 + i for i in range(8)]
        states = [
            _make_state(0, prompt_ids=prompt, response_ids=resp_a, labels=[IGNORE_IDX] * 3000 + resp_a, logprobs=None),
            _make_state(1, prompt_ids=prompt, response_ids=resp_b, labels=[IGNORE_IDX] * 3000 + resp_b, logprobs=None),
        ]
        plan, _, _ = _make_tree_batch(states, pack_max_length=8192, dp_size=2)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 3015.0
        # Verify materialized lengths under dynamic_tree_pad_align=512 stay 3072 + 512 (not 8192 + 8192).
        mat_lens = []
        for rank_idx in range(2):
            batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=8192, rank=rank_idx)
            spec = PackSpec(need_visual=False, need_routed_experts=False, device="cpu", dynamic_tree_pad_align=512)
            for pack_indices in rank_plan.steps[0]:
                full_pack = batch.pack(tuple(pack_indices), spec)
                mat_lens.append(int(full_pack.loss_fields["shifted_labels"].shape[1]))
        assert sorted(mat_lens) == [512, 3072]

    def test_tree_packer_respects_coarse_bucket_wave_cost_and_multistep_sample_trials(self):
        # Codex P0/P1 regressions:
        # 1) Multi-wave coarse-bucket cost: 7 pairs (3 of len 2501, 4 of len 2201, each pair with
        #    100-token distinct tails) on DP=2, cap=8192. Best-fit bucket sum is 8192 + 3072 = 11264,
        #    while naive raw-token balancing yields 6144 + 6144 = 12288; packer must keep 11264.
        # 2) Multi-step sample reduction (optimizer_steps=2): two segments sharing session_id
        #    must not regress into splitting across steps.
        states = []
        uid = 0
        for pair_idx in range(1, 8):
            prompt_len = 2401 if pair_idx <= 3 else 2101
            prompt = [pair_idx] * prompt_len
            for tail_tok in (100, 101):
                resp = [tail_tok] * 100
                st = _make_state(
                    uid,
                    prompt_ids=prompt,
                    response_ids=resp,
                    labels=[IGNORE_IDX] * prompt_len + resp,
                    logprobs=None,
                    group_id=0,
                )
                st.session_id = "shared_sess" if uid in (0, 4) else f"sess_{uid}"
                states.append(st)
                uid += 1

        # Case 1: optimizer_steps=1 — bucket-aware wave cost keeps 8192 + 3072 = 11264 (not 12288).
        plan_s1, _, _ = _make_tree_batch(states, pack_max_length=8192, dp_size=2, optimizer_steps=1)
        spec = PackSpec(need_visual=False, need_routed_experts=False, device="cpu", dynamic_tree_pad_align=512)
        wave_lens = []
        for rank_idx in range(2):
            batch, rank_plan, _ = _local_batch(states, plan_s1, pack_max_length=8192, rank=rank_idx)
            wave_lens.append(
                [int(batch.pack(tuple(p), spec).loss_fields["shifted_labels"].shape[1]) for p in rank_plan.steps[0]]
            )
        assert sum(max(wave_lens[0][w], wave_lens[1][w]) for w in range(len(wave_lens[0]))) == 8192 + 3072

        # Case 2: optimizer_steps=2 — shared-session segments stay in the same optimizer step.
        plan_s2, controller_s2, _ = _make_tree_batch(states, pack_max_length=8192, dp_size=2, optimizer_steps=2)
        totals = controller_s2._trial_supervised_tokens([states], plan_s2)
        assert totals[0] == totals[4] == 200

    def test_tree_packer_keeps_best_fit_for_unchecked_routed_experts(self):
        # Codex P1 regression: without route digests (has_unchecked_routed_experts=True),
        # four independent groups sharing a 1500-token prefix with routes (A, A, B, B) pack
        # into one 3400-node tree pack (bucket 4096) under best-fit; splitting by token count
        # alone mixes (A, B) in both packs and forces both to fall back to full 8192 linear.
        shared_prefix = [10 + (i % 400) for i in range(1500)]
        route_a = np.zeros((1600, NUM_LAYERS, TOPK), dtype=np.uint16)
        route_b = np.ones((1600, NUM_LAYERS, TOPK), dtype=np.uint16)
        states = []
        for gid, routes in enumerate((route_a, route_a, route_b, route_b)):
            prompt = shared_prefix + [2000 + gid]
            resp = [3000 + gid * 100 + i for i in range(100)]
            st = _make_state(
                gid,
                prompt_ids=prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(prompt) + resp,
                logprobs=None,
                routed_experts=_ROUTE_STORE.put(routes),
                group_id=gid,
            )
            assert st.route_block_hashes is None
            states.append(st)

        plan, _, _ = _make_tree_batch(states, pack_max_length=8192, dp_size=2, optimizer_steps=1)
        assert plan.metrics["tree_pack_count"] == 1.0
        spec = PackSpec(need_visual=False, need_routed_experts=True, device="cpu", dynamic_tree_pad_align=512)
        mat_lens = []
        tree_metas = []
        for rank_idx in range(2):
            batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=8192, rank=rank_idx)
            for pack_indices in rank_plan.steps[0]:
                full_pack = batch.pack(tuple(pack_indices), spec)
                mat_lens.append(int(full_pack.loss_fields["shifted_labels"].shape[1]))
                tree_metas.append(full_pack.seq_ctx.tree_meta is not None)
        assert sorted(mat_lens) == [512, 4096]
        assert sum(tree_metas) == 1

    def test_tree_packer_keeps_best_fit_for_mixed_routed_and_unrouted_batch(self):
        # Codex P0 regression: 6 groups (2 rollouts each, 1701 shared prompt + 100 tail -> 1900
        # tree edges/group, distinct first tokens) where groups 0..3 have R3 routed experts +
        # digests and groups 4..5 are unrouted. Best-fit keeps pure packs (7600 routed + 3800
        # unrouted), whereas LPT balancing would mix routed and unrouted in both ranks and raise
        # ValueError in TrainBatch._materialize_tree_pack.
        routes = np.zeros((1800, NUM_LAYERS, TOPK), dtype=np.uint16)
        states = []
        uid = 0
        for gid in range(6):
            prompt = [100 + gid] + [500 + (i % 300) for i in range(1700)]
            for leaf in range(2):
                resp = [4000 + gid * 200 + leaf * 100 + i for i in range(100)]
                tokens = prompt + resp
                labels = [IGNORE_IDX] * len(prompt) + resp
                states.append(
                    _make_r3_digest_state(
                        uid,
                        tokens,
                        labels,
                        routes if gid < 4 else None,
                        group_id=gid,
                        prompt_len=len(prompt),
                    )
                )
                uid += 1

        plan, _, _ = _make_tree_batch(states, pack_max_length=8192, dp_size=2, optimizer_steps=1)
        spec = PackSpec(need_visual=False, need_routed_experts=True, device="cpu", dynamic_tree_pad_align=512)
        routed_pack_counts = []
        for rank_idx in range(2):
            batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=8192, rank=rank_idx)
            for pack_indices in rank_plan.steps[0]:
                full_pack = batch.pack(tuple(pack_indices), spec)
                assert full_pack.seq_ctx.tree_meta is not None
                routed_pack_counts.append(full_pack.seq_ctx.rollout_routed_experts is not None)
        assert sorted(routed_pack_counts) == [False, True]

    def test_tree_packer_uses_real_sp_align_not_tp_times_sp_and_releases_tries(self, monkeypatch):
        # Codex P1 regressions:
        # 1) With TP=2, SP=8, DP=2 (world_size=32, data_replicate_size=16, sp_size=8), dynamic
        #    tree padding aligns to 1024 (from SP=8), NOT 2048 (from TP*SP=16). Using real
        #    align=1024 keeps the per-wave max bucket sum at 11264 instead of regressing to 12288.
        # 2) Best-fit trie states are cleared before _try_balance_tree_units runs so two full
        #    trie forests never coexist in memory.
        import gc

        from xtuner.v1.rl.trainer import pack as pack_mod

        specs = [(3300, 1), (2700, 8), (2700, 8), (2500, 8), (2200, 2), (1500, 4), (1500, 2), (1000, 8)]
        states = []
        uid = 0
        for gid, (tree_tokens, count) in enumerate(specs):
            prefix_len = tree_tokens - 199
            tail_len = 200 // count
            prompt = [100 + gid] + [1000 + gid * 5000 + i for i in range(prefix_len - 1)]
            for leaf in range(count):
                resp = [100000 + gid * 1000 + leaf * 100 + i for i in range(tail_len)]
                states.append(
                    _make_state(
                        uid,
                        prompt_ids=prompt,
                        response_ids=resp,
                        labels=[IGNORE_IDX] * len(prompt) + resp,
                        logprobs=None,
                        group_id=gid,
                    )
                )
                uid += 1

        observed_live_tries: list[int] = []
        orig_try_balance = pack_mod._try_balance_tree_units

        def _spy_try_balance(*args, **kwargs):
            gc.collect()
            observed_live_tries.append(sum(1 for obj in gc.get_objects() if isinstance(obj, pack_mod._TreePackState)))
            return orig_try_balance(*args, **kwargs)

        monkeypatch.setattr(pack_mod, "_try_balance_tree_units", _spy_try_balance)

        controller = TrainingController(workers=[object()] * 32, has_critic=False)
        cfg = _worker_snapshot(strategy="tree", pack_max_length=8192, optimizer_steps=1, sp_size=8)
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            plan = controller._build_pack_plan(states, 8192, cfg, data_replicate_size=16)

        assert observed_live_tries == [0]
        spec = PackSpec(need_visual=False, need_routed_experts=False, device="cpu", dynamic_tree_pad_align=1024)
        wave_lens = []
        for rank_idx in range(2):
            batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=8192, rank=rank_idx)
            wave_lens.append(
                [int(batch.pack(tuple(p), spec).loss_fields["shifted_labels"].shape[1]) for p in rank_plan.steps[0]]
            )
        assert sum(max(wave_lens[0][w], wave_lens[1][w]) for w in range(len(wave_lens[0]))) == 11264

    def test_tree_packer_rejects_fewer_waves_when_fallback_bucket_cost_worsens(self):
        # Codex P1 regression: DP=8, cap=11776, align=512 with (7x1, 5x2, 7x16) groups.
        # Balanced packing shrinks 4 waves to 3 by creating 17 linear-fallback singletons,
        # worsening per-wave max bucket cost from 30208 to 35328; packer must keep 30208.
        from xtuner.v1.rl.trainer.pack import select_tree_pack_length

        group_specs = [(7, 1, 8401, 100), (5, 2, 5901, 100), (7, 16, 3117, 10)]
        samples = []
        lengths = []
        gid = 0
        for num_groups, count, prompt_len, resp_len in group_specs:
            for _ in range(num_groups):
                prompt = [100 + gid] + [1000 + gid * 10000 + i for i in range(prompt_len - 1)]
                for leaf in range(count):
                    resp = [500000 + gid * 1000 + leaf * 100 + i for i in range(resp_len)]
                    tokens = tuple(prompt + resp)
                    labels = tuple([IGNORE_IDX] * prompt_len + resp)
                    samples.append(TreePackSample(input_ids=tokens, labels=labels, group_id=gid))
                    lengths.append(len(tokens) - 1)
                gid += 1

        packer = RLDataPacker(11776, 8, 1, 1, pack_strategy="tree", tree_pad_align=512)
        plan = packer.plan(lengths, tree_samples=samples)
        num_waves = len(plan.ranks[0].steps[0])
        assert num_waves == 4
        bucket_sum = 0
        for wave in range(num_waves):
            wave_max = 0
            for rank in plan.ranks:
                pack = rank.steps[0][wave]
                if not pack:
                    continue
                key = tuple(rank.global_indices[i] for i in pack)
                eff = packer._last_tree_tokens[key]
                lin = sum(lengths[idx] for idx in key)
                falls_back = len(key) < 2 or (lin <= 11776 and (eff == lin or lin / eff < 1.15))
                bucket = 11776 if falls_back else select_tree_pack_length(eff, pack_max_length=11776, align=512)
                wave_max = max(wave_max, bucket)
            bucket_sum += wave_max
        assert bucket_sum == 30208

    def test_tree_packer_does_not_duplicate_shared_prefix_on_equal_bucket_tie(self):
        # Codex P1 regression: DP=8, cap=8192, align=512 with 8 groups (2 rollouts each)
        # sharing a 2400-token prefix + group marker + 1 supervised tail token. Best-fit
        # keeps one 2416-node tree (bucket 3072 + 7x512 dummy); splitting into eight 2402-node
        # trees ties on max bucket 3072 while inflating total tree nodes 8x (2416 -> 19216).
        samples = []
        lengths = []
        shared = [10] * 2400
        for gid in range(8):
            prompt = shared + [20 + gid]
            for leaf in range(2):
                tail = [500 + gid * 10 + leaf]
                tokens = tuple(prompt + tail)
                labels = tuple([IGNORE_IDX] * len(prompt) + tail)
                samples.append(TreePackSample(input_ids=tokens, labels=labels, group_id=gid))
                lengths.append(len(tokens) - 1)

        packer = RLDataPacker(8192, 8, 1, 1, pack_strategy="tree", tree_pad_align=512)
        plan = packer.plan(lengths, tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 2416.0

    def test_r3_planner_uses_linear_capacity_bound(self):
        prompt = [3, 4, 5, 6, 7, 8]
        resp_a = [20, 21, 22]
        resp_b = [23, 24, 25]
        tokens_a = prompt + resp_a
        tokens_b = prompt + resp_b
        labels_a = [IGNORE_IDX] * 6 + resp_a
        labels_b = [IGNORE_IDX] * 6 + resp_b
        r3_a = _r3_rows(tokens_a).astype(np.uint16)
        r3_b = _r3_rows(tokens_b).astype(np.uint16)
        r3_a[2] = (r3_a[2] + 1) % N_EXPERTS
        while np.array_equal(r3_a[2], r3_b[2]):
            r3_b[2] = (r3_b[2] + 1) % N_EXPERTS
        states = [
            _make_state(0, prompt_ids=prompt, response_ids=resp_a, labels=labels_a, routed_experts=_ROUTE_STORE.put(r3_a)),
            _make_state(1, prompt_ids=prompt, response_ids=resp_b, labels=labels_b, routed_experts=_ROUTE_STORE.put(r3_b)),
        ]
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=11)
        assert plan.metrics["tree_pack_count"] == 2.0
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=11)
        assert len(rank_plan.steps[0]) == 2
        for pack_indices in rank_plan.steps[0]:
            full_pack = batch.pack(tuple(pack_indices), _cpu_spec(need_routed_experts=True))
            assert full_pack.loss_fields["shifted_labels"].shape == (1, 11)


# ---------------------------------------------------------------------------
# 2. Real producer seam: GRPO G=8 + R3 + token rollout_is + SP=4
# ---------------------------------------------------------------------------


class TestGRPOSeam:
    def test_materialize_conserves_labels_advantages_r3_logprobs(self):
        states = _make_grpo_states(with_r3=True)
        advantages = [round(-0.8 + 0.2 * k, 3) for k in range(8)]
        tree_plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        tree_batch, tree_rank, _ = _local_batch(states, tree_plan, pack_max_length=128, advantages=advantages)
        tree_pack = tree_batch.pack(tree_rank.steps[0][0], _cpu_spec(need_routed_experts=True))
        assert tree_pack.seq_ctx.tree_meta is not None

        lin_batch, lin_rank, _ = _local_batch(
            states, tree_plan, pack_max_length=128, advantages=advantages, tree_packing=False
        )
        # linear plan must include all 8 samples linearly (88 <= 128)
        linear_pack = lin_batch.pack(lin_rank.steps[0][0], _cpu_spec(need_routed_experts=True))
        assert linear_pack.seq_ctx.tree_meta is None
        _assert_token_conservation(states, tree_pack, linear_pack)

        ctx = tree_pack.seq_ctx
        r3 = ctx.rollout_routed_experts
        assert isinstance(r3, torch.Tensor) and r3.shape == (128, NUM_LAYERS, TOPK)
        assert r3.dtype == torch.uint16
        real = r3[: ctx.tree_meta.num_real_tokens].long()
        assert (real >= 0).all() and (real < N_EXPERTS).all()
        pad = r3[ctx.tree_meta.num_real_tokens :].long()
        assert pad.shape[0] == ctx.num_padding
        assert (pad >= 0).all() and (pad < N_EXPERTS).all()

        # R3 rows align with the direct packer output (shared nodes use identical expert keys).
        direct = pack_samples_to_tree(
            [torch.tensor(state.input_ids, dtype=torch.long) for state in states],
            [torch.tensor(state.labels, dtype=torch.long) for state in states],
            128,
            routed_experts_list=[torch.from_numpy(_r3_rows(state.input_ids)) for state in states],
            loss_reduction="token",
        )
        assert torch.equal(real, direct.routed_experts[: direct.num_real_tokens].long())

    def test_grpo_loss_logprob_and_token_rollout_is_match_linear(self):
        states = _make_grpo_states(with_r3=True)
        advantages = [round(-0.8 + 0.2 * k, 3) for k in range(8)]
        tree_plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        tree_batch, tree_rank, _ = _local_batch(states, tree_plan, pack_max_length=128, advantages=advantages)
        tree_pack = tree_batch.pack(tree_rank.steps[0][0], _cpu_spec(need_routed_experts=True))
        lin_batch, lin_rank, _ = _local_batch(
            states, tree_plan, pack_max_length=128, advantages=advantages, tree_packing=False
        )
        lin_pack = lin_batch.pack(lin_rank.steps[0][0], _cpu_spec(need_routed_experts=True))
        _assert_token_conservation(states, tree_pack, lin_pack)

        tree_lp = _forward_seq_ctx(tree_pack, is_tree=True)
        lin_lp = _forward_seq_ctx(lin_pack, is_tree=False)
        # LogProbConfig builds from full pack data on both paths.
        for pack in (tree_pack, lin_pack):
            ctx = LogProbConfig(mode="eager").build({"shifted_labels": pack.loss_fields["shifted_labels"]}, device="cpu")
            assert ctx is not None
            assert ctx.loss_kwargs.shifted_labels.shape == (1, 128)

        loss_cfg = _policy_cfg(
            rollout_is=RolloutImportanceSampling(
                rollout_is_level="token", rollout_is_mode="truncate", rollout_is_threshold=(1.2, 0.8)
            )
        )
        metrics = []
        losses = []
        for pack, old_lp in ((tree_pack, tree_lp), (lin_pack, lin_lp)):
            data = pack.loss_fields
            lctx = loss_cfg.build(
                {
                    "shifted_labels": data["shifted_labels"],
                    "advantages": data["advantages"],
                    "old_logprobs": old_lp,
                    "rollout_logprobs": data["rollout_logprobs"],
                },
                device="cpu",
            )
            assert lctx is not None
            assert lctx.loss_kwargs.shifted_labels.shape == data["shifted_labels"].shape
            mismatch, is_metrics = lctx.compute_rollout_is(None, pack.seq_ctx.seq_lens_q)
            metrics.append((mismatch, is_metrics))
            # Forward/backward on the tiny dense model with the same weights.
            model = _tiny_dense_model()
            ctx = pack.seq_ctx
            if ctx.tree_meta is None:
                ctx.block_mask = _linear_doc_block_mask(ctx.input_ids.shape[1], ctx.cu_seq_lens_q)
            lctx2 = loss_cfg.build(
                {
                    "shifted_labels": data["shifted_labels"],
                    "advantages": data["advantages"],
                    "old_logprobs": old_lp,
                    "rollout_logprobs": data["rollout_logprobs"],
                },
                device="cpu",
            )
            batch_ctxs = GRPOLossContext.build_batches([lctx2])
            warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
            out = model(seq_ctx=ctx, loss_ctx={"lm": batch_ctxs[0]})
            losses.append(out["loss"].detach())
        assert abs(losses[0].item() - losses[1].item()) < 1e-5
        # Token-level IS metrics over supervised tokens agree.
        assert metrics[0][0].keys() == metrics[1][0].keys() and metrics[0][0]
        assert metrics[0][1].keys() == metrics[1][1].keys() and metrics[0][1]
        for key in metrics[0][0]:
            assert abs(metrics[0][0][key] - metrics[1][0][key]) < 1e-4, key
        for key in metrics[0][1]:
            assert abs(metrics[0][1][key] - metrics[1][1][key]) < 1e-4, key

    def test_sp4_split_preserves_tree_meta_and_r3_shard(self):
        states = _make_grpo_states(with_r3=True)
        advantages = [0.1 * k for k in range(8)]
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=advantages)
        full_pack = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=True))
        ctx = full_pack.seq_ctx
        assert ctx.tree_meta is not None and ctx.block_mask is None
        assert ctx.rollout_routed_experts is not None and ctx.rollout_routed_experts.shape == (128, NUM_LAYERS, TOPK)

        class _FakeMesh:
            def __init__(self, size, rank):
                self._size, self._rank = size, rank

            def size(self):
                return self._size

            def get_local_rank(self):
                return self._rank

            def get_group(self):
                return self

        for rank in range(4):
            mesh = _FakeMesh(4, rank)
            with patch("xtuner.v1.data_proto.utils.dist.get_rank", lambda group, r=rank: r):
                shard_pack = batch.pack(
                    rank_plan.steps[0][0],
                    _cpu_spec(need_routed_experts=True, sp_mesh=mesh),
                )
            shard = shard_pack.seq_ctx
            assert shard.tree_meta is not None
            assert shard.tree_meta.num_tokens == 128
            assert shard.block_mask is None
            assert shard.input_ids.shape == (1, 32)
            assert shard.mask.shape == (1, 32)
            assert torch.equal(
                shard.mask,
                (ctx.tree_meta.tok_tin < ctx.tree_meta.num_segments).unsqueeze(0)[:, rank * 32 : (rank + 1) * 32],
            )
            assert shard.rollout_routed_experts.shape == (32, NUM_LAYERS, TOPK)
            assert torch.equal(
                shard.rollout_routed_experts.long(),
                ctx.rollout_routed_experts[rank * 32 : (rank + 1) * 32].long(),
            )

        yielded = list(batch.iter_packs(rank_plan.steps[0], _cpu_spec(need_routed_experts=True)))
        assert len(yielded) == 1
        assert yielded[0].seq_ctx.rollout_routed_experts.long().sum().item() > 0


# ---------------------------------------------------------------------------
# 3. Multi-branch agent tree (claimed masks + Ray-like R3 list refs)
# ---------------------------------------------------------------------------


class TestAgentTreeSeam:
    def test_agent_tree_claimed_masks_conserve_and_match_linear(self):
        states = _make_agent_states(with_r3=False)
        advantages = [0.5, -0.25, 0.75, -0.5]
        tree_plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        tree_batch, tree_rank, _ = _local_batch(states, tree_plan, pack_max_length=128, advantages=advantages)
        tree_pack = tree_batch.pack(tree_rank.steps[0][0], _cpu_spec())
        ctx = tree_pack.seq_ctx
        assert ctx.tree_meta is not None
        assert tree_plan.metrics["tree_compression_ratio"] > 1.15
        lin_batch, lin_rank, _ = _local_batch(
            states, tree_plan, pack_max_length=128, advantages=advantages, tree_packing=False
        )
        lin_pack = lin_batch.pack(lin_rank.steps[0][0], _cpu_spec())
        _assert_token_conservation(states, tree_pack, lin_pack)
        assert int((tree_pack.loss_fields["shifted_labels"] != IGNORE_IDX).sum()) == sum(
            sum(1 for label in state.labels[1:] if label != IGNORE_IDX) for state in states
        )
        tree_lp = _forward_seq_ctx(tree_pack, is_tree=True)
        lin_lp = _forward_seq_ctx(lin_pack, is_tree=False)
        loss_cfg = _policy_cfg()
        losses = []
        for pack, old_lp, is_tree in (
            (tree_pack, tree_lp, True),
            (lin_pack, lin_lp, False),
        ):
            data = pack.loss_fields
            lctx = loss_cfg.build(
                {
                    "shifted_labels": data["shifted_labels"],
                    "advantages": data["advantages"],
                    "old_logprobs": old_lp,
                    "rollout_logprobs": data["rollout_logprobs"],
                },
                device="cpu",
            )
            assert lctx is not None
            assert lctx.compute_rollout_is(None, pack.seq_ctx.seq_lens_q)[0] is not None
            model = _tiny_dense_model()
            ctx = pack.seq_ctx
            if not is_tree:
                ctx.block_mask = _linear_doc_block_mask(ctx.input_ids.shape[1], ctx.cu_seq_lens_q)
            lctx2 = loss_cfg.build(
                {
                    "shifted_labels": data["shifted_labels"],
                    "advantages": data["advantages"],
                    "old_logprobs": old_lp,
                    "rollout_logprobs": data["rollout_logprobs"],
                },
                device="cpu",
            )
            warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
            out = model(seq_ctx=ctx, loss_ctx={"lm": GRPOLossContext.build_batches([lctx2])[0]})
            losses.append(out["loss"].detach())
        assert abs(losses[0].item() - losses[1].item()) < 1e-5

    def test_r3_divergence_on_shared_prefix_forks_exact_nodes(self):
        prompt = [3, 4, 5, 6, 7, 8]
        resp_a = [20, 21, 22]
        resp_b = [23, 24, 25]
        leaves = [prompt + resp_a, prompt + resp_b]
        labels = [[IGNORE_IDX] * 6 + resp_a, [IGNORE_IDX] * 6 + resp_b]
        aligned_a = _r3_rows(leaves[0])
        aligned_b = _r3_rows(leaves[1])
        # Shared ignored prefix transition #2 gets different routed experts (batch-size dependent).
        aligned_a[2] = (aligned_a[2] + 1) % N_EXPERTS
        while np.array_equal(aligned_a[2], aligned_b[2]):
            aligned_b[2] = (aligned_b[2] + 1) % N_EXPERTS
        tree = pack_samples_to_tree(
            leaves,
            labels,
            128,
            advantages_list=[0.1, -0.1],
            rollout_logprobs_list=[[0.0] * (len(leaves[0]) - 1), [0.0] * (len(leaves[1]) - 1)],
            routed_experts_list=[torch.from_numpy(aligned_a), torch.from_numpy(aligned_b)],
            loss_reduction="token",
        )
        # Transition 2 must not merge because its expert row differs; others still share.
        idx_a = tree.sample_token_indices[0].tolist()
        idx_b = tree.sample_token_indices[1].tolist()
        assert idx_a[2] != idx_b[2]
        assert idx_a[0] == idx_b[0] and idx_a[1] == idx_b[1]
        assert tree.num_real_tokens == len(leaves[0]) - 1 + len(leaves[1]) - 1 - 2
        assert torch.equal(tree.routed_experts[idx_a[2]].long(), torch.from_numpy(aligned_a[2]))
        assert torch.equal(tree.routed_experts[idx_b[2]].long(), torch.from_numpy(aligned_b[2]))

    def test_trial_grad_tokens_uses_supervising_owner_source(self):
        tokens0 = [1, 2, 3, 4]
        tokens1 = [1, 2, 5, 6]
        labels0 = [IGNORE_IDX, IGNORE_IDX, 3, IGNORE_IDX]
        labels1 = [IGNORE_IDX, 2, 5, IGNORE_IDX]
        states = [
            _make_state(0, prompt_ids=[1], response_ids=tokens0[1:], labels=labels0, logprobs=None),
            _make_state(1, prompt_ids=[1], response_ids=tokens1[1:], labels=labels1, logprobs=None),
        ]
        validate_train_group(states, task_name="math")
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": False,
            "tree_packing": True,
            "trial_supervised_tokens": [1, 2],
        }
        rank_plan = RankPlan(global_indices=(0, 1), steps=(((0, 1),),))
        batch = TrainBatch(
            states,
            rank_plan,
            attrs,
            _distillation_adapter(),
            pack_max_length=16,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, 0.2])
        pack = batch.pack((0, 1), _cpu_spec())
        assert pack.seq_ctx.tree_meta is not None
        direct = pack_samples_to_tree(
            [torch.tensor(state.input_ids, dtype=torch.long) for state in states],
            [torch.tensor(state.labels, dtype=torch.long) for state in states],
            16,
            advantages_list=[0.1, 0.2],
            loss_reduction="token",
        )
        idx0 = direct.sample_token_indices[0].tolist()
        idx1 = direct.sample_token_indices[1].tolist()
        assert idx0[0] == idx1[0]
        trial_tokens = pack.loss_fields["trial_grad_tokens"]
        assert trial_tokens[0, idx0[0]].item() == 2
        assert trial_tokens[0, idx0[1]].item() == 1
        assert trial_tokens[0, idx1[1]].item() == 2
        assert trial_tokens[0, idx0[2]].item() == 0
        assert trial_tokens[0, idx1[2]].item() == 0

    def test_agent_r3_ray_like_list_refs_and_ndarray_padding(self):
        states = _make_agent_states(with_r3=True)
        # State 0 carries a multi-turn Ray list of ObjectRefs (one duplicate leading row dropped).
        raw0 = np.concatenate(
            [
                np.zeros((1, NUM_LAYERS, TOPK), dtype=np.int64),
                _r3_rows(states[0].input_ids, offset=0),
            ],
            axis=0,
        )
        split = len(raw0) // 2
        states[0].routed_experts = [_ROUTE_STORE.put(raw0[:split]), _ROUTE_STORE.put(raw0[split:])]
        # State 1 carries a uint8 ObjectRef; states 2/3 carry int64 ObjectRefs.
        states[1].routed_experts = _ROUTE_STORE.put(_r3_rows(states[1].input_ids).astype(np.uint8))
        for state in states:
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        validate_train_group(states, task_name="math")
        advantages = [0.5, -0.25, 0.75, -0.5]
        tree_plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        tree_batch, tree_rank, _ = _local_batch(states, tree_plan, pack_max_length=128, advantages=advantages)
        rng_before = torch.get_rng_state()
        pack = tree_batch.pack(tree_rank.steps[0][0], _cpu_spec(need_routed_experts=True))
        assert torch.equal(rng_before, torch.get_rng_state())
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None
        r3 = ctx.rollout_routed_experts
        assert r3 is not None and r3.shape == (128, NUM_LAYERS, TOPK) and r3.dtype == torch.uint16
        real = r3[: ctx.tree_meta.num_real_tokens].long()
        assert (real >= 0).all() and (real < N_EXPERTS).all()
        pad = r3[ctx.tree_meta.num_real_tokens :].long()
        assert (pad >= 0).all() and (pad < N_EXPERTS).all()
        aligned_list = [raw0[1:].astype(np.int64)] + [_r3_rows(state.input_ids) for state in states[1:]]
        direct = pack_samples_to_tree(
            [torch.tensor(state.input_ids, dtype=torch.long) for state in states],
            [torch.tensor(state.labels, dtype=torch.long) for state in states],
            128,
            advantages_list=advantages,
            routed_experts_list=[torch.from_numpy(arr) for arr in aligned_list],
            loss_reduction="token",
        )
        assert ctx.tree_meta.num_real_tokens == direct.num_real_tokens
        assert torch.equal(real, direct.routed_experts[: direct.num_real_tokens].long())


# ---------------------------------------------------------------------------
# 4. Orthogonal edge cases: single, fallback, all-masked, empty placeholder
# ---------------------------------------------------------------------------


class TestOrthogonalPacks:
    def test_single_sample_uses_linear_path_and_resolves_r3(self):
        states = _make_grpo_states(n=1, with_r3=True)
        advantages = [0.5]
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        # Single sample stays linear even when tree strategy is configured.
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=advantages)
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=True))
        ctx = pack.seq_ctx
        assert ctx.tree_meta is None
        assert ctx.rollout_routed_experts.shape == (128, NUM_LAYERS, TOPK)
        assert ctx.rollout_routed_experts.dtype == torch.uint16

    def test_no_sharing_multi_sample_falls_back_to_linear(self):
        states = []
        for uid in range(3):
            prompt = [40 + uid * 20 + j for j in range(6)]
            response = [50 + uid * 20 + j for j in range(3)]
            tokens = prompt + response
            labels = [IGNORE_IDX] * 6 + response
            states.append(
                _make_state(
                    uid,
                    prompt_ids=prompt,
                    response_ids=response,
                    labels=labels,
                    logprobs=[0.0] * len(tokens),
                    routed_experts=_ROUTE_STORE.put(_r3_rows(tokens, offset=uid)),
                    group_id=uid,
                )
            )
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        assert plan.metrics["tree_compression_ratio"] == 1.0
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=[0.1, 0.2, 0.3])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=True))
        ctx = pack.seq_ctx
        assert ctx.tree_meta is None
        assert ctx.rollout_routed_experts.shape == (128, NUM_LAYERS, TOPK)

    def test_all_masked_supervision_sample_packs_without_error(self):
        prompt = list(range(3, 11))
        states = []
        for uid in range(2):
            tokens = prompt + [30 + uid * 4, 31 + uid * 4]
            labels = [IGNORE_IDX] * len(tokens)  # fully masked: nothing supervised
            states.append(
                _make_state(
                    uid,
                    prompt_ids=prompt,
                    response_ids=tokens[len(prompt) :],
                    labels=labels,
                    logprobs=[0.0] * len(tokens),
                    group_id=0,
                )
            )
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=[0.0, 0.0])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None
        assert bool((pack.loss_fields["shifted_labels"] == IGNORE_IDX).all())
        assert int(pack.loss_fields["advantages"].abs().sum().item()) == 0
        lctx = _policy_cfg().build(
            {
                "shifted_labels": pack.loss_fields["shifted_labels"],
                "advantages": pack.loss_fields["advantages"],
                "old_logprobs": torch.zeros_like(pack.loss_fields["shifted_labels"], dtype=torch.float32),
            },
            device="cpu",
        )
        assert lctx is not None
        assert (
            LogProbConfig(mode="eager").build({"shifted_labels": pack.loss_fields["shifted_labels"]}, device="cpu")
            is not None
        )

    def test_empty_placeholder_pack_materializes_all_padding(self):
        states = _make_grpo_states(n=2)
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=[0.1, 0.2])
        pack = batch.pack((), _cpu_spec())
        assert pack.indices == () and pack.lengths == ()
        assert pack.loss_fields["shifted_labels"].shape == (1, 128)
        assert bool((pack.loss_fields["shifted_labels"] == IGNORE_IDX).all())
        assert pack.seq_ctx.tree_meta is None
        assert pack.seq_ctx.num_padding == 128

    def test_low_compression_tree_keeps_tree_pack_when_linear_overflows(self):
        prompt = [1, 2]
        tokens_a = prompt + [3, 4, 5, 6]
        tokens_b = prompt + [7, 8, 9, 10]
        labels_a = [IGNORE_IDX, IGNORE_IDX, 3, 4, 5, 6]
        labels_b = [IGNORE_IDX, IGNORE_IDX, 7, 8, 9, 10]
        states = [
            _make_state(0, prompt_ids=prompt, response_ids=tokens_a[2:], labels=labels_a, logprobs=None),
            _make_state(1, prompt_ids=prompt, response_ids=tokens_b[2:], labels=labels_b, logprobs=None),
        ]
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=9)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert abs(plan.metrics["tree_compression_ratio"] - 10.0 / 9.0) < 1e-6
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=9, advantages=[0.1, 0.2])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        assert pack.seq_ctx.tree_meta is not None
        assert pack.seq_ctx.input_ids.shape == (1, 9)
        assert pack.loss_fields["shifted_labels"].shape == (1, 9)

    @pytest.mark.parametrize("with_r3", [False, True])
    @pytest.mark.parametrize("rollout_is", [False, True])
    def test_matrix_grpo_and_agent_pack_and_is(self, with_r3, rollout_is):
        for factory in (_make_grpo_states, _make_agent_states):
            states = factory(with_r3=with_r3)
            advantages = [float(i) / 10 for i in range(len(states))]
            plan, _, _ = _make_tree_batch(states, pack_max_length=128)
            batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=advantages)
            pack = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=with_r3))
            data = pack.loss_fields
            assert pack.seq_ctx.tree_meta is not None or len(states) < 2
            if with_r3:
                assert pack.seq_ctx.rollout_routed_experts.shape == (128, NUM_LAYERS, TOPK)
            if rollout_is:
                cfg = _policy_cfg(
                    rollout_is=RolloutImportanceSampling(
                        rollout_is_level="token",
                        rollout_is_mode="mask",
                        rollout_is_threshold=(1.2, 0.8),
                        rollout_is_mask_threshold=(1.2, 0.8),
                    )
                )
                lctx = cfg.build(
                    {
                        "shifted_labels": data["shifted_labels"],
                        "advantages": data["advantages"],
                        "old_logprobs": torch.zeros_like(data["shifted_labels"], dtype=torch.float32),
                        "rollout_logprobs": data["rollout_logprobs"],
                    },
                    device="cpu",
                )
                assert lctx is not None
                mismatch, is_metrics = lctx.compute_rollout_is(None, pack.seq_ctx.seq_lens_q)
                assert mismatch and is_metrics
                assert all(isinstance(v, (int, float)) for v in mismatch.values())
                assert all(isinstance(v, (int, float)) for v in is_metrics.values())


# ---------------------------------------------------------------------------
# 5. Fail-fast boundary guards
# ---------------------------------------------------------------------------


def _real_worker_cfg(**overrides) -> WorkerConfig:
    values = {
        "model_cfg": Qwen3DenseConfig(
            vocab_size=64,
            max_position_embeddings=128,
            eos_token_id=2,
            bos_token_id=1,
            num_hidden_layers=1,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=False,
            rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0),
            attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=8),
            compile_cfg=False,
        ),
        "optim_cfg": AdamWConfig(lr=1e-6),
        "loss_cfg": _policy_cfg(),
        "lr_cfg": LRConfig(),
        "fsdp_cfg": FSDPConfig(torch_compile=False),
        "load_from": "/tmp/dummy",
        "pack_max_length": 128,
        "pack_strategy": "tree",
    }
    values.update(overrides)
    return WorkerConfig(**values)


class TestFailFastGuards:
    def test_critic_rejected_on_worker_controller_and_batch(self):
        with pytest.raises(NotImplementedError, match="critic"):
            validate_tree_packing_worker_config(
                _worker_snapshot(critic_cfg=SimpleNamespace(model_cfg=MODEL_CFG))
            )
        states = _make_grpo_states(n=2)
        controller = TrainingController(workers=[object()])
        controller._has_critic = True
        with pytest.raises(NotImplementedError, match="critic"):
            controller._build_pack_plan(states, 128, _worker_snapshot(), data_replicate_size=1)
        batch_plan, _, cfg = _make_tree_batch(states, pack_max_length=128)
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["returns", "old_values"],
            "has_routed_experts": False,
            "tree_packing": True,
        }
        with pytest.raises(NotImplementedError, match="critic"):
            TrainBatch(
                states,
                batch_plan.ranks[0],
                attrs,
                _distillation_adapter(),
                pack_max_length=128,
                model_cfg=MODEL_CFG,
                teacher_loss_keys=[],
                distillation_config=None,
            )

    def test_non_token_rollout_is_rejected_only_when_enabled(self):
        bad = _policy_cfg(
            rollout_is=RolloutImportanceSampling(
                rollout_is_level="sequence",
                rollout_is_mode="truncate",
                rollout_is_threshold=(1.2, 0.8),
            )
        )
        with pytest.raises(ValueError, match="token-level rollout_is"):
            validate_tree_packing_worker_config(_worker_snapshot(loss_cfg=bad))
        ok = _policy_cfg(rollout_is=RolloutImportanceSampling(rollout_is_level="sequence"))
        validate_tree_packing_worker_config(_worker_snapshot(loss_cfg=ok))
        with pytest.raises(ValueError, match="token-level rollout_is"):
            _real_worker_cfg(loss_cfg=bad)

    def test_rollout_is_veto_threshold_rejected(self):
        veto_cfg = _policy_cfg(
            rollout_is=RolloutImportanceSampling(
                rollout_is_level="token",
                rollout_is_mode="truncate",
                rollout_is_veto_threshold=(1e-4, 5e-5),
            )
        )
        with pytest.raises(ValueError, match="rollout_is_veto_threshold"):
            validate_tree_packing_worker_config(_worker_snapshot(loss_cfg=veto_cfg))
        with pytest.raises(ValueError, match="rollout_is_veto_threshold"):
            _real_worker_cfg(loss_cfg=veto_cfg)
        states = _make_grpo_states(n=2)
        controller = TrainingController(workers=[object()])
        with pytest.raises(ValueError, match="rollout_is_veto_threshold"):
            controller._build_pack_plan(
                states, 128, _worker_snapshot(loss_cfg=veto_cfg), data_replicate_size=1
            )
        one_sided = SimpleNamespace(
            rollout_is_level="token",
            rollout_is_mode="truncate",
            rollout_is_threshold=None,
            rollout_is_mask_threshold=None,
            rollout_is_veto_threshold=(1e-4, None),
        )
        with pytest.raises(ValueError, match="rollout_is_veto_threshold"):
            validate_tree_packing_worker_config(_worker_snapshot(loss_cfg=SimpleNamespace(rollout_is=one_sided)))
        with pytest.raises(ValueError, match="rollout_is_veto_threshold"):
            controller._build_pack_plan(
                states,
                128,
                _worker_snapshot(loss_cfg=SimpleNamespace(rollout_is=one_sided)),
                data_replicate_size=1,
            )

    def test_plain_mla_and_kpool_backends_validated_in_config(self):
        from xtuner.v1.model.moe.glm53.nope_dsa_mla import NoPEDSAMLAConfig
        from xtuner.v1.module.attention.mla import MLAConfig

        plain = MLAConfig(
            num_attention_heads=2,
            head_dim=16,
            kv_lora_rank=8,
            q_lora_rank=None,
            qk_rope_head_dim=4,
            qk_nope_head_dim=12,
            v_head_dim=12,
        )
        with pytest.raises(NotImplementedError, match="MultiLatentAttention"):
            validate_tree_packing_worker_config(
                _worker_snapshot(model_cfg=SimpleNamespace(attention=plain, mtp_config=None))
            )
        for bad_backend in ("lmdeploy_fp8", "tilelang_cooperative"):
            nope_bad = NoPEDSAMLAConfig.model_construct(
                num_attention_heads=64,
                head_dim=256,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_rope_head_dim=0,
                qk_nope_head_dim=256,
                v_head_dim=256,
                index_kpool=4,
                indexer_backend=bad_backend,
                indexer_balance_sp=False,
            )
            with pytest.raises(NotImplementedError, match=bad_backend):
                validate_tree_packing_worker_config(
                    _worker_snapshot(model_cfg=SimpleNamespace(attention=nope_bad, mtp_config=None))
                )
        nope_balance_sp = NoPEDSAMLAConfig.model_construct(
            num_attention_heads=64,
            head_dim=256,
            kv_lora_rank=512,
            q_lora_rank=1536,
            qk_rope_head_dim=0,
            qk_nope_head_dim=256,
            v_head_dim=256,
            index_kpool=4,
            indexer_backend="tilelang",
            indexer_balance_sp=True,
        )
        with pytest.raises(NotImplementedError, match="indexer_balance_sp"):
            validate_tree_packing_worker_config(
                _worker_snapshot(model_cfg=SimpleNamespace(attention=nope_balance_sp, mtp_config=None))
            )
        for ok_backend in ("tilelang", "tilelang_deepselect", "lmdeploy_bf16", "torch"):
            nope_ok = NoPEDSAMLAConfig.model_construct(
                num_attention_heads=64,
                head_dim=256,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_rope_head_dim=0,
                qk_nope_head_dim=256,
                v_head_dim=256,
                index_kpool=4,
                indexer_backend=ok_backend,
                indexer_balance_sp=False,
            )
            validate_tree_packing_worker_config(
                _worker_snapshot(model_cfg=SimpleNamespace(attention=nope_ok, mtp_config=None))
            )

    def test_mha_eager_attention_rejected_flash_and_flex_allowed(self):
        eager = MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attn_impl="eager_attention",
        )
        with pytest.raises(NotImplementedError, match="eager_attention"):
            validate_tree_packing_worker_config(
                _worker_snapshot(model_cfg=SimpleNamespace(attention=eager, mtp_config=None))
            )
        for impl in ("flash_attention", "flex_attention"):
            cfg = MHAConfig(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                attn_impl=impl,
            )
            validate_tree_packing_worker_config(
                _worker_snapshot(model_cfg=SimpleNamespace(attention=cfg, mtp_config=None))
            )

    def test_mixed_multimodal_glm53_2d_and_qwen35_3d_mrope_tier1(self):
        # 1. GLM-5.3-Flash VL style (2D NoPE): pure-text samples carry inert mm_info={"num_img_tokens": [0]},
        #    mixed with real image samples carrying valid mm_token_type_ids == 1 at image placeholder positions.
        text_states = _make_grpo_states(n=4)
        for state in text_states:
            state.mm_info = {
                "num_img_tokens": [0],
                "mm_token_type_ids": np.zeros((1, len(state.input_ids) - 1), dtype=np.int64),
            }
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)

        mm_states = _make_grpo_states(n=2)
        for idx, state in enumerate(mm_states):
            state.rollout_id = 100 + idx
            state.group_id = 99
            mm_type = np.zeros((1, len(state.input_ids) - 1), dtype=np.int64)
            mm_type[0, 1] = 1  # 1x2x2 image -> 1 merged visual token (merge_size=2)
            state.mm_info = {
                "pixel_values": torch.ones((4, 3), dtype=torch.float32) * (idx + 1),
                "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4],
                "mm_token_type_ids": mm_type,
            }
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)

        mixed = text_states + mm_states
        plan = TrainingController(workers=[object()])._build_pack_plan(
            mixed, 64, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] >= 1.0
        assert plan.metrics["tree_compression_ratio"] > 1.0
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
            "tree_packing": True,
        }
        rank_plan = plan.ranks[0]
        local_states = [mixed[i] for i in rank_plan.global_indices]
        batch = TrainBatch(
            local_states,
            rank_plan,
            attrs,
            _distillation_adapter(),
            pack_max_length=64,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1 * i for i in range(len(local_states))])
        packs = [
            batch.pack(pack_indices, PackSpec(need_visual=True, need_routed_experts=False, device="cpu"))
            for step in rank_plan.steps
            for pack_indices in step
            if pack_indices
        ]
        # Distinct images on mm_states[0] vs mm_states[1] both survive with 1:1 mm_token_type_ids alignment!
        assert any(p.seq_ctx.tree_meta is not None for p in packs)
        total_vis_grids = sum(
            int(p.seq_ctx.image_grid_thw.shape[0]) for p in packs if p.seq_ctx.image_grid_thw is not None
        )
        total_vis_marks = sum(
            int((p.seq_ctx.mm_token_type_ids == 1).sum().item())
            for p in packs
            if p.seq_ctx.mm_token_type_ids is not None
        )
        assert total_vis_grids == 2
        assert total_vis_marks == 2
        for p in packs:
            assert p.seq_ctx.position_ids.ndim == 2

        # 2. Qwen3.5-VL style (3D MRoPE): pure-text tree packs broadcast position_ids to (3, 1, L),
        #    and 2D consumers preserve non-root tree depths via drop_3d_position_ids.
        qwen_states = _make_grpo_states(n=4)
        for state in qwen_states:
            seq_len = len(state.input_ids) - 1
            state.position_ids = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, None, :], (3, 1, seq_len)).copy()
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        plan_3d = TrainingController(workers=[object()])._build_pack_plan(
            qwen_states, 64, _worker_snapshot(), data_replicate_size=1
        )
        attrs_3d = {**attrs, "use_3d_position_ids": True}
        rp_3d = plan_3d.ranks[0]
        batch_3d = TrainBatch(
            [qwen_states[i] for i in rp_3d.global_indices],
            rp_3d,
            attrs_3d,
            _distillation_adapter(),
            pack_max_length=64,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch_3d.set_advantages([0.1, -0.1, 0.2, -0.2])
        pack_3d = batch_3d.pack(
            rp_3d.steps[0][0],
            PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu"),
        )
        assert pack_3d.seq_ctx.tree_meta is not None
        assert pack_3d.seq_ctx.position_ids.shape == (3, 1, 64)
        pack_2d = batch_3d.pack(
            rp_3d.steps[0][0],
            PackSpec(need_visual=False, need_routed_experts=False, position_layout="2d", device="cpu"),
        )
        assert pack_2d.seq_ctx.position_ids.shape == (1, 64)
        assert torch.equal(pack_2d.seq_ctx.position_ids, pack_3d.seq_ctx.position_ids[0])

    def test_100pct_multimodal_and_video_and_dp_snake_balance(self):
        # 1. 100% multimodal batch (including videos) routes cleanly to linear LPT with 0 tree packs.
        mm_only = _make_grpo_states(n=4)
        for idx, state in enumerate(mm_only):
            state.rollout_id = idx
            state.group_id = idx
            if idx == 0:
                state.mm_info = {
                    "pixel_values_videos": np.ones((8, 3), dtype=np.float32),
                    "video_grid_thw": np.array([[2, 2, 2]], dtype=np.int64),
                }
            else:
                state.mm_info = {
                    "pixel_values": np.ones((16 * (idx + 1), 3), dtype=np.float32),
                    "image_grid_thw": np.array([[1, 4, 4 * (idx + 1)]], dtype=np.int64),
                    "num_img_tokens": [16 * (idx + 1)],
                }
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        plan_mm = TrainingController(workers=[object()])._build_pack_plan(
            mm_only, 64, _worker_snapshot(), data_replicate_size=1
        )
        assert plan_mm.metrics["tree_pack_count"] == 0.0
        assert plan_mm.metrics["tree_compression_ratio"] == 1.0
        assert sum(len(r.global_indices) for r in plan_mm.ranks) == 4

        # 2. Multi-DP (#2493) snake balance spreads visual patch load evenly across 4 DP ranks.
        dp_states = []
        for g in range(4):
            for s in _make_grpo_states(n=4):
                s.rollout_id = len(dp_states)
                s.group_id = g
                dp_states.append(s)
        for m in range(4):
            s = _make_grpo_states(n=1)[0]
            s.rollout_id = len(dp_states)
            s.group_id = 100 + m
            patches = (m + 1) * 100
            s.mm_info = {
                "pixel_values": np.ones((patches, 3), dtype=np.float32),
                "image_grid_thw": np.array([[1, 10, patches // 10]], dtype=np.int64),
                "num_img_tokens": [patches],
            }
            s.set_training_fields(input_ids=s.input_ids, labels=s.labels, logprobs=s.logprobs)
            dp_states.append(s)
        plan_dp = TrainingController(workers=[object()] * 4)._build_pack_plan(
            dp_states, 64, _worker_snapshot(optimizer_steps=2), data_replicate_size=1
        )
        assert len(plan_dp.ranks) == 4
        # Each DP rank receives exactly 1 of the 4 visual samples (no clumping onto 1 rank).
        mm_ids = {len(dp_states) - 4 + m for m in range(4)}
        per_rank_mm = [sum(1 for gid in r.global_indices if gid in mm_ids) for r in plan_dp.ranks]
        assert per_rank_mm == [1, 1, 1, 1]
        assert 1.0 <= plan_dp.metrics["tree_pack_count"] <= 4.0
        assert plan_dp.metrics["tree_compression_ratio"] > 1.0

    def test_tier2_shared_image_vit_dedup_slice_ref_long_prompt_and_sample_trials(self, monkeypatch):
        from xtuner.v1.rl.trainer import train_batch as tb_mod

        IMG = 55
        vlm_cfg = SimpleNamespace(
            image_token_id=IMG,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            text_config=MODEL_CFG,
        )

        # 1. K=4 rollouts sharing a 2-image prompt (16 tokens > pack_max_length // 3 = 16 -> tests Trap T2-3!),
        #    with a single shared ObjectRef (Path B) where branches fork after Image 1 and carry distinct Image 2.
        class _FakeRef:
            def __init__(self, tag: str):
                self._tag = tag

            def hex(self) -> str:
                return self._tag

        monkeypatch.setattr(tb_mod.ray, "ObjectRef", _FakeRef)
        ref_store: dict[_FakeRef, torch.Tensor] = {}
        shared_img_ref = _FakeRef("aa11")
        ref_store[shared_img_ref] = torch.arange(32, dtype=torch.float32).reshape(8, 4)  # 2x (1,2,2)=4 patches

        def _fake_ray_get(refs):
            return [ref_store[r] for r in refs]

        monkeypatch.setattr(tb_mod.ray, "get", _fake_ray_get)

        # Prompt has 2 images of 1 merged token each (4 patches each) + text = 18 tokens (> 48 // 3 = 16!).
        prompt = [1, IMG, 2, 3, 4, 5, 6, 7, 8, 9, IMG, 10, 11, 12, 13, 14, 15, 16]
        states = []
        for i in range(4):
            resp = [30 + i, 40 + i, 50 + i]
            full_ids = prompt + resp
            full_lbls = [IGNORE_IDX] * len(prompt) + resp
            mm_type = np.zeros((1, len(full_ids) - 1), dtype=np.int64)
            mm_type[0, 1] = 1
            mm_type[0, 10] = 1
            st = _make_state(
                i,
                prompt_ids=prompt,
                response_ids=resp,
                labels=full_lbls,
                logprobs=[0.0] * len(prompt) + [-0.2] * len(resp),
            )
            st.group_id = 7
            st.mm_info = {
                "pixel_values": shared_img_ref,
                "image_grid_thw": np.array([[1, 2, 2], [1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4, 4],
                "mm_token_type_ids": mm_type,
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            states.append(st)

        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 48, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        # All 4 long-prompt siblings stay in 1 tree pack; ViT patches drop 4x (32 -> 8)!
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_linear_mm_patches"] == 32.0
        assert plan.metrics["tree_packed_mm_patches"] == 8.0
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
            "tree_packing": True,
        }
        rp = plan.ranks[0]
        batch = TrainBatch(
            [states[i] for i in rp.global_indices],
            rp,
            attrs,
            _distillation_adapter(),
            pack_max_length=48,
            model_cfg=vlm_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, -0.1, 0.2, -0.2])
        pack = batch.pack(rp.steps[0][0], PackSpec(need_visual=True, need_routed_experts=False, device="cpu"))
        assert pack.seq_ctx.tree_meta is not None
        assert pack.seq_ctx.image_grid_thw is not None and pack.seq_ctx.image_grid_thw.shape == (2, 3)
        assert pack.seq_ctx.num_img_tokens == [[4, 4]]
        assert isinstance(pack.seq_ctx.pixel_values, torch.Tensor)
        assert pack.seq_ctx.pixel_values.shape == (8, 4)
        assert torch.equal(pack.seq_ctx.pixel_values, ref_store[shared_img_ref])
        assert int((pack.seq_ctx.mm_token_type_ids == 1).sum().item()) == 2

        # 2. Codex P1 regression: multi-segment mixed Trial (1 image + 1 text per session, distinct text prefixes,
        #    full packs, DP=2, optimizer_steps=2, loss_reduction='sample') MUST NOT split any Trial across steps!
        mm_trial_states = []
        for sid in (0, 1):
            # Image segment (full pack of 8 edges)
            img_prompt = [100 + sid * 10, IMG, 102, 103, 104]
            img_resp = [105, 106, 107, 108]
            s_img = _make_state(
                sid * 2,
                prompt_ids=img_prompt,
                response_ids=img_resp,
                labels=[IGNORE_IDX] * len(img_prompt) + img_resp,
            )
            s_img.session_id = sid
            s_img.group_id = 0
            mm_t = np.zeros((1, len(s_img.input_ids) - 1), dtype=np.int64)
            mm_t[0, 1] = 1
            s_img.mm_info = {
                "pixel_values": torch.ones((4, 3), dtype=torch.float32) * (sid + 1),
                "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4],
                "mm_token_type_ids": mm_t,
            }
            s_img.set_training_fields(input_ids=s_img.input_ids, labels=s_img.labels, logprobs=s_img.logprobs)
            # Pure-text segment (full pack of 8 edges, distinct prefix)
            txt_prompt = [200 + sid * 10, 201, 202, 203, 204]
            txt_resp = [205, 206, 207, 208]
            s_txt = _make_state(
                sid * 2 + 1,
                prompt_ids=txt_prompt,
                response_ids=txt_resp,
                labels=[IGNORE_IDX] * len(txt_prompt) + txt_resp,
            )
            s_txt.session_id = sid
            s_txt.group_id = 0
            s_txt.set_training_fields(input_ids=s_txt.input_ids, labels=s_txt.labels, logprobs=s_txt.logprobs)
            mm_trial_states.extend([s_img, s_txt])

        cfg_sample = _worker_snapshot(
            model_cfg=vlm_cfg,
            optimizer_steps=2,
            loss_cfg=_policy_cfg(loss_reduction="sample"),
        )
        plan_trials = TrainingController(workers=[object(), object()])._build_pack_plan(
            mm_trial_states, 8, cfg_sample, data_replicate_size=1
        )
        # Must NOT raise "All segments of a trial must be in the same optimizer step"!
        totals = TrainingController._trial_supervised_tokens([mm_trial_states], plan_trials)
        assert totals == [8, 8, 8, 8]

    def test_tier2_real_glm53_splice_qwen3vl_mrope_path_a_refs_and_dp_dedup_balance(self, monkeypatch):
        from xtuner.v1.model.compose.glm53.modeling_glm53 import Glm53ForConditionalGeneration
        from xtuner.v1.model.compose.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
        from xtuner.v1.module.rope.rope import Qwen3VLTextRotaryEmbedding
        from xtuner.v1.rl.trainer import train_batch as tb_mod

        IMG = 55
        vlm_cfg = SimpleNamespace(
            image_token_id=IMG,
            video_token_id=56,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            text_config=MODEL_CFG,
        )

        class _FakeRef:
            def __init__(self, tag: str):
                self._tag = tag

            def hex(self) -> str:
                return self._tag

        monkeypatch.setattr(tb_mod.ray, "ObjectRef", _FakeRef)
        ref_shared = _FakeRef("img0")
        ref_a = _FakeRef("img1a")
        ref_b = _FakeRef("img1b")
        ref_store = {
            ref_shared: torch.full((4, 3), 10.0),
            ref_a: torch.full((4, 3), 20.0),
            ref_b: torch.full((4, 3), 30.0),
        }
        monkeypatch.setattr(tb_mod.ray, "get", lambda refs: [ref_store[r] for r in refs])

        # 1. GLM-5.3 real prompt-only mm_token_type_ids + Path A list[ObjectRef] (shared img0 + distinct img1a/img1b):
        #    verify real Glm53ForConditionalGeneration._splice writes BFS-ordered visual features cleanly!
        glm_states = []
        for idx, (second_ref, branch_tok) in enumerate(((ref_a, 71), (ref_b, 72))):
            # Prompt has 2 images (1 merged token each) -> prompt-only mm_token_type_ids shape (1, len(prompt)).
            prompt = [1, IMG, 2, branch_tok, IMG, 3]
            resp = [80 + idx, 90 + idx]
            st = _make_state(
                idx,
                prompt_ids=prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(prompt) + resp,
                logprobs=[0.0] * len(prompt) + [-0.1] * len(resp),
            )
            st.group_id = 11
            st.mm_info = {
                "pixel_values": [ref_shared, second_ref],
                "image_grid_thw": np.array([[1, 2, 2], [1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4, 4],
                "mm_token_type_ids": np.array([[0, 1, 0, 0, 1, 0]], dtype=np.int64),  # prompt-only!
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            glm_states.append(st)

        plan_glm = TrainingController(workers=[object()])._build_pack_plan(
            glm_states, 32, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        assert plan_glm.metrics["tree_pack_count"] == 1.0
        assert plan_glm.metrics["tree_linear_mm_patches"] == 16.0
        assert plan_glm.metrics["tree_packed_mm_patches"] == 12.0  # shared img0 deduplicated!

        rp_glm = plan_glm.ranks[0]
        attrs_glm = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
            "tree_packing": True,
        }
        batch_glm = TrainBatch(
            [glm_states[i] for i in rp_glm.global_indices],
            rp_glm,
            attrs_glm,
            _distillation_adapter(),
            pack_max_length=32,
            model_cfg=vlm_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch_glm.set_advantages([0.2, -0.2])
        pack_glm = batch_glm.pack(rp_glm.steps[0][0], PackSpec(need_visual=True, need_routed_experts=False, device="cpu"))
        assert pack_glm.seq_ctx.tree_meta is not None
        assert pack_glm.seq_ctx.pixel_values.shape == (12, 3)
        # BFS order: [img0 (10.0), img1a (20.0), img1b (30.0)]
        assert pack_glm.seq_ctx.pixel_values[:, 0].tolist() == [10.0] * 4 + [20.0] * 4 + [30.0] * 4
        # Call real Glm53ForConditionalGeneration._splice!
        fake_glm = SimpleNamespace()
        inputs_embeds = torch.zeros((1, 32, 4), dtype=torch.float32)
        vis_feats = torch.tensor([[10.0] * 4, [20.0] * 4, [30.0] * 4], dtype=torch.float32)
        spliced = Glm53ForConditionalGeneration._splice(
            fake_glm, inputs_embeds, pack_glm.seq_ctx.mm_token_type_ids, vis_feats, {1: 3}, sequence_parallel_mesh=None
        )
        vis_positions = (pack_glm.seq_ctx.mm_token_type_ids[0] == 1).nonzero(as_tuple=False).reshape(-1).tolist()
        assert len(vis_positions) == 3
        assert [float(spliced[0, pos, 0].item()) for pos in vis_positions] == [10.0, 20.0, 30.0]

        # 2. Qwen3-VL real get_placeholder_mask + Qwen3VLTextRotaryEmbedding 3D MRoPE parity on Tier-2 tree pack:
        qwen_states = []
        pos_refs = []
        for idx, (second_ref, branch_tok) in enumerate(((ref_a, 71), (ref_b, 72))):
            prompt = [1, IMG, 2, branch_tok, IMG, 3]
            resp = [80 + idx, 90 + idx]
            full_len = len(prompt) + len(resp) - 1
            pos3d = np.stack(
                [
                    np.arange(full_len, dtype=np.int64),
                    np.array([0, 10, 2, 3, 20 + idx, 5, 6], dtype=np.int64),
                    np.array([0, 11, 2, 3, 21 + idx, 5, 6], dtype=np.int64),
                ],
                axis=0,
            )[:, None, :]
            pos_refs.append(pos3d)
            st = _make_state(
                10 + idx,
                prompt_ids=prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(prompt) + resp,
                logprobs=[0.0] * len(prompt) + [-0.1] * len(resp),
            )
            st.group_id = 12
            st.position_ids = pos3d
            st.mm_info = {
                "pixel_values": [ref_shared, second_ref],
                "image_grid_thw": np.array([[1, 2, 2], [1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4, 4],
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            qwen_states.append(st)

        plan_q = TrainingController(workers=[object()])._build_pack_plan(
            qwen_states, 32, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        rp_q = plan_q.ranks[0]
        batch_q = TrainBatch(
            [qwen_states[i] for i in rp_q.global_indices],
            rp_q,
            {**attrs_glm, "use_3d_position_ids": True},
            _distillation_adapter(),
            pack_max_length=32,
            model_cfg=vlm_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch_q.set_advantages([0.2, -0.2])
        pack_q = batch_q.pack(
            rp_q.steps[0][0],
            PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu"),
        )
        assert pack_q.seq_ctx.tree_meta is not None
        assert pack_q.seq_ctx.position_ids.shape == (3, 1, 32)
        fake_qwen = SimpleNamespace(config=vlm_cfg)
        vis_mask_q, vis_out_q, ds_out_q = Qwen3VLForConditionalGeneration.get_placeholder_mask(
            fake_qwen,
            pack_q.seq_ctx.input_ids,
            visual_features=vis_feats,
            deepstack_visual_embeds=[vis_feats],
            origin_pixel_len=12,
            sequence_parallel_mesh=None,
        )
        assert int(vis_mask_q.sum().item()) == 3
        assert torch.equal(vis_out_q, vis_feats) and torch.equal(ds_out_q[0], vis_feats)

        rope_cfg = SimpleNamespace(
            max_position_embeddings=128,
            head_dim=24,
            rope_theta=10000.0,
            rope_parameters_cfg=SimpleNamespace(mrope_section=(4, 4, 4), rope_theta=10000.0),
            rope_scaling_cfg=None,
            partial_rotary_factor=1.0,
        )
        mrope = Qwen3VLTextRotaryEmbedding(rope_cfg, device="cpu")
        x_dummy = torch.zeros((1, 32, 24), dtype=torch.float32)
        cos_tree, sin_tree = mrope(x_dummy, pack_q.seq_ctx.position_ids)
        # Verify shared root prefix (0..2) and forked branches match linear Qwen3VLTextRotaryEmbedding exactly.
        cos_lin0, sin_lin0 = mrope(x_dummy[:, :7], torch.as_tensor(pos_refs[0]))
        torch.testing.assert_close(cos_tree[:, :3], cos_lin0[:, :3])
        torch.testing.assert_close(sin_tree[:, :3], sin_lin0[:, :3])

        # 3. Deduplicated DP #2493 visual balance: K=8 rollouts sharing one 100-patch image (tree cost=100, NOT 800!)
        #    plus 2 distinct 100-patch image samples across DP=2 must balance [200, 100], not [800, 200]!
        dp2_states = []
        shared_big_ref = _FakeRef("big_shared")
        big_prompt = [1] + [IMG] * 25 + [2]  # 25 merged tokens = 100 patches (1x10x10)
        for i in range(8):
            resp = [30 + i, 40 + i]
            st = _make_state(
                i,
                prompt_ids=big_prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(big_prompt) + resp,
                logprobs=[0.0] * len(big_prompt) + [-0.1] * len(resp),
            )
            st.group_id = 0
            st.mm_info = {
                "pixel_values": shared_big_ref,
                "image_grid_thw": np.array([[1, 10, 10]], dtype=np.int64),
                "num_img_tokens": [100],
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            dp2_states.append(st)
        for j in range(2):
            uniq_ref = _FakeRef(f"uniq_{j}")
            u_prompt = [500 + j] + [IMG] * 25 + [2]
            resp = [60 + j, 70 + j]
            st = _make_state(
                100 + j,
                prompt_ids=u_prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(u_prompt) + resp,
                logprobs=[0.0] * len(u_prompt) + [-0.1] * len(resp),
            )
            st.group_id = 10 + j
            st.mm_info = {
                "pixel_values": uniq_ref,
                "image_grid_thw": np.array([[1, 10, 10]], dtype=np.int64),
                "num_img_tokens": [100],
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            dp2_states.append(st)
        plan_dp2 = TrainingController(workers=[object(), object()])._build_pack_plan(
            dp2_states, 64, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        assert plan_dp2.metrics["tree_linear_mm_patches"] == 1000.0
        assert plan_dp2.metrics["tree_packed_mm_patches"] == 300.0
        # Deduplicated patch loads across the 2 DP ranks must be balanced (100 vs 200), never 800 vs 200!
        per_rank_dedup_patches = []
        for rank in plan_dp2.ranks:
            # Each unique ref present on this rank is encoded once per tree pack.
            rank_patches = 0
            for step in rank.steps:
                for p in step:
                    if not p:
                        continue
                    refs_in_pack = {dp2_states[rank.global_indices[idx]].mm_info["pixel_values"] for idx in p}
                    rank_patches += 100 * len(refs_in_pack)
            per_rank_dedup_patches.append(rank_patches)
        assert sorted(per_rank_dedup_patches) == [100, 200]

    def test_tier2_blind_review_regressions_video_tok_mrope_fork_and_sample_video_metrics(self, monkeypatch):
        from xtuner.v1.rl.trainer import train_batch as tb_mod

        IMG = 55
        VID = 56
        vlm_cfg = SimpleNamespace(
            image_token_id=IMG,
            video_token_id=VID,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            text_config=MODEL_CFG,
        )

        # 1. P0 regression: rogue video_token_id emitted inside response must not poison a Qwen3-VL tree pack
        #    (would otherwise mismatch image|video mask in Qwen3VLForConditionalGeneration.get_placeholder_mask).
        shared_px = torch.ones((4, 3), dtype=torch.float32)
        s_clean = _make_state(
            0,
            prompt_ids=[1, IMG, 2],
            response_ids=[10, 11, 12],
            labels=[IGNORE_IDX, IGNORE_IDX, IGNORE_IDX, 10, 11, 12],
            logprobs=[0.0, 0.0, 0.0, -0.1, -0.1, -0.1],
        )
        s_clean.group_id = 1
        s_clean.mm_info = {
            "pixel_values": shared_px,
            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
            "num_img_tokens": [4],
        }
        s_clean.set_training_fields(input_ids=s_clean.input_ids, labels=s_clean.labels, logprobs=s_clean.logprobs)

        s_rogue_vid = _make_state(
            1,
            prompt_ids=[1, IMG, 2],
            response_ids=[10, VID, 12],  # non-final video_token_id in response!
            labels=[IGNORE_IDX, IGNORE_IDX, IGNORE_IDX, 10, VID, 12],
            logprobs=[0.0, 0.0, 0.0, -0.1, -0.1, -0.1],
        )
        s_rogue_vid.group_id = 1
        s_rogue_vid.mm_info = {
            "pixel_values": shared_px,
            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
            "num_img_tokens": [4],
        }
        s_rogue_vid.set_training_fields(
            input_ids=s_rogue_vid.input_ids, labels=s_rogue_vid.labels, logprobs=s_rogue_vid.logprobs
        )
        plan_vid = TrainingController(workers=[object()])._build_pack_plan(
            [s_clean, s_rogue_vid], 16, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        # Rogue video_token_id sample is isolated from s_clean (never merged into a shared tree pack!).
        assert sorted(tuple(plan_vid.ranks[0].global_indices[i] for i in p) for p in plan_vid.ranks[0].steps[0]) == [
            (0,),
            (1,),
        ]
        assert plan_vid.metrics["tree_compression_ratio"] == 1.0

        # Also verify the pre-forward hard guard in _materialize_tree_pack catches video_token_id directly.
        orig_extract = tb_mod.extract_image_spans_and_keys
        monkeypatch.setattr(
            tb_mod,
            "extract_image_spans_and_keys",
            lambda *a, **kw: orig_extract(*a, **{**kw, "video_token_id": None}),
        )
        rp_force = RankPlan(global_indices=(0, 1), steps=(((0, 1),),))
        attrs_force = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
            "tree_packing": True,
        }
        batch_force = TrainBatch(
            [s_clean, s_rogue_vid],
            rp_force,
            attrs_force,
            _distillation_adapter(),
            pack_max_length=16,
            model_cfg=vlm_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch_force.set_advantages([0.1, -0.1])
        with pytest.raises(RuntimeError, match="visual placeholder mismatch"):
            batch_force.pack((0, 1), PackSpec(need_visual=True, need_routed_experts=False, device="cpu"))
        monkeypatch.setattr(tb_mod, "extract_image_spans_and_keys", orig_extract)

        # 2. P1 regression: same image key with diverging intra-image 3D MRoPE axis (2x 7-edge samples,
        #    atomic rewind -> 13 tokens) must not be over-packed into capacity 12.
        px2 = torch.ones((8, 3), dtype=torch.float32)  # 1x2x4 -> 2 merged tokens
        mrope_states = []
        for idx, w_delta in enumerate((0, 1)):
            prompt = [1, IMG, IMG, 2, 3, 4]
            resp = [20 + idx, 30 + idx]
            pos3d = np.stack(
                [
                    np.arange(7, dtype=np.int64),
                    np.array([0, 1, 1, 2, 3, 4, 5], dtype=np.int64),
                    np.array([0, 1, 2 + w_delta, 3, 4, 5, 6], dtype=np.int64),
                ],
                axis=0,
            )[:, None, :]
            st = _make_state(
                idx,
                prompt_ids=prompt,
                response_ids=resp,
                labels=[IGNORE_IDX] * len(prompt) + resp,
                logprobs=[0.0] * len(prompt) + [-0.1] * len(resp),
            )
            st.group_id = 2
            st.position_ids = pos3d
            st.mm_info = {
                "pixel_values": px2,
                "image_grid_thw": np.array([[1, 2, 4]], dtype=np.int64),
                "num_img_tokens": [8],
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            mrope_states.append(st)
        plan_mrope = TrainingController(workers=[object()])._build_pack_plan(
            mrope_states, 12, _worker_snapshot(model_cfg=vlm_cfg), data_replicate_size=1
        )
        rp_m = plan_mrope.ranks[0]
        # 13 > 12 -> must split into 2 separate packs rather than overflowing capacity 12!
        assert len(rp_m.steps[0]) == 2
        batch_m = TrainBatch(
            [mrope_states[i] for i in rp_m.global_indices],
            rp_m,
            {**attrs_force, "use_3d_position_ids": True},
            _distillation_adapter(),
            pack_max_length=12,
            model_cfg=vlm_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch_m.set_advantages([0.1, -0.1])
        for pack_idx in rp_m.steps[0]:
            ready = batch_m.pack(
                pack_idx, PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu")
            )
            assert ready.seq_ctx.input_ids.shape[1] == 12

        # 3. P1 regression: loss_reduction='sample' + optimizer_steps=2 retains linear video patch metrics (116 -> 108).
        sv_states = []
        for idx in range(2):
            st = _make_state(
                idx,
                prompt_ids=[1, IMG, IMG, 2],
                response_ids=[40 + idx, 50 + idx],
                labels=[IGNORE_IDX] * 4 + [40 + idx, 50 + idx],
                logprobs=[0.0] * 4 + [-0.1, -0.1],
            )
            st.session_id = 0
            st.group_id = 0
            st.mm_info = {
                "pixel_values": px2,
                "image_grid_thw": np.array([[1, 2, 4]], dtype=np.int64),
                "num_img_tokens": [8],
            }
            st.set_training_fields(input_ids=st.input_ids, labels=st.labels, logprobs=st.logprobs)
            sv_states.append(st)
        s_vid = _make_state(
            2,
            prompt_ids=[90, 91, 92],
            response_ids=[93, 94],
            labels=[IGNORE_IDX, IGNORE_IDX, IGNORE_IDX, 93, 94],
            logprobs=[0.0, 0.0, 0.0, -0.1, -0.1],
        )
        s_vid.session_id = 1
        s_vid.group_id = 1
        s_vid.mm_info = {
            "pixel_values_videos": np.ones((100, 3), dtype=np.float32),
            "video_grid_thw": np.array([[1, 10, 10]], dtype=np.int64),
        }
        s_vid.set_training_fields(input_ids=s_vid.input_ids, labels=s_vid.labels, logprobs=s_vid.logprobs)
        sv_states.append(s_vid)
        cfg_sv = _worker_snapshot(model_cfg=vlm_cfg, optimizer_steps=2, loss_cfg=_policy_cfg(loss_reduction="sample"))
        plan_sv = TrainingController(workers=[object()])._build_pack_plan(sv_states, 32, cfg_sv, data_replicate_size=1)
        assert plan_sv.metrics["tree_linear_mm_patches"] == 116.0
        assert plan_sv.metrics["tree_packed_mm_patches"] == 108.0
        assert TrainingController._trial_supervised_tokens([sv_states], plan_sv) == [4, 4, 2]

    def test_mtp_and_distillation_rejected(self):
        model_cfg = _real_worker_cfg().model_cfg
        assert getattr(model_cfg, "mtp_config", None) is None
        mtp_cfg = model_cfg.model_copy(update={"mtp_config": MTPConfig(num_layers=1)})
        with pytest.raises(NotImplementedError, match="MTP"):
            _real_worker_cfg(model_cfg=mtp_cfg)
        frozen = model_cfg.model_copy(update={"mtp_config": MTPConfig(num_layers=1, frozen=True)})
        _real_worker_cfg(model_cfg=frozen)  # frozen MTP is inert and allowed

        distill = DistillationConfig(
            loss_config=DistillationLossConfig(
                policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2}
            ),
            teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://teacher"])],
            data_source_teacher_map={"math": "teacher"},
        )
        with pytest.raises(NotImplementedError, match="distillation"):
            _real_worker_cfg(distillation_config=distill)
        with pytest.raises(NotImplementedError, match="train_teacher_manager_config"):
            validate_tree_packing_worker_config(
                _worker_snapshot(train_teacher_manager_config=SimpleNamespace(teachers=[]))
            )

    def test_tree_materialize_rejects_critic_teacher_and_mixed_rollout_logprobs(self):
        states = _make_grpo_states(n=2)
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=[0.1, 0.2])
        # Mixed rollout_logprobs presence must fail fast even on the tree path.
        second = batch._samples[1]
        second.rollout_logprobs = None
        with pytest.raises(ValueError, match="rollout_logprobs"):
            batch.pack(rank_plan.steps[0][0], _cpu_spec())
        # Teacher loss keys are rejected at construction.
        with pytest.raises(NotImplementedError, match="distillation"):
            TrainBatch(
                states,
                rank_plan,
                {
                    "rollout_idx": 0,
                    "use_3d_position_ids": False,
                    "pack_loss_keys": ["rollout_logprobs"],
                    "has_routed_experts": False,
                    "tree_packing": True,
                },
                _distillation_adapter(),
                pack_max_length=128,
                model_cfg=MODEL_CFG,
                teacher_loss_keys=["teacher_logprobs"],
                distillation_config=None,
            )

    def test_legacy_default_strategy_unchanged(self):
        cfg = _real_worker_cfg(pack_strategy="legacy")
        assert cfg.pack_strategy == "legacy"
        states = _make_grpo_states(n=2)
        plan, _, _ = _make_tree_batch(states, pack_max_length=128, strategy="legacy")
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, tree_packing=False)
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        assert pack.seq_ctx.tree_meta is None


# ---------------------------------------------------------------------------
# 6. GLM-5.3-Flash frozen=True vs frozen=False MTP & Partial Rollout / PackSpec
# ---------------------------------------------------------------------------


def _tiny_glm53_cfg(*, mtp_config: MTPConfig | None):
    from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig
    from xtuner.v1.model.moe.glm53.nope_dsa_mla import NoPEDSAMLAConfig
    from xtuner.v1.module.decoder_layer.mhc import MHCConfig
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    return Glm53TextMoEConfig(
        vocab_size=128,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1],
        num_hidden_layers=2,
        first_k_dense_replace=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=48,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        attention=NoPEDSAMLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_rope_head_dim=0,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_topk=4,
            index_head_dim=8,
            index_n_heads=2,
            index_kpool=4,
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        linear_attention=None,
        glm53_layer_types=[
            "deepseek_sparse_attention",
            "deepseek_sparse_attention",
        ],
        mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
        router=NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
        ),
        mtp_config=mtp_config,
        dispatcher=None,
        ep_size=1,
        compile_cfg=False,
    )


class TestGlm53TreeMTPGuard:
    def test_glm53_frozen_mtp_runs_tree_forward_while_active_mtp_fails_fast(self, monkeypatch):
        import xtuner.v1.module.dispatcher.base as disp_base
        import xtuner.v1.module.grouped_linear.moe_group_linear as moe_gl
        from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch

        def _cpu_group_gemm(x: torch.Tensor, w: torch.Tensor, tpe: torch.Tensor) -> torch.Tensor:
            chunks = torch.split(x, [int(c) for c in tpe.tolist()], dim=0)
            return torch.cat([c @ w_e.T for c, w_e in zip(chunks, w)], dim=0)

        orig_histc = torch.histc

        def _cpu_histc(x: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:  # noqa: A002
            if x.device.type == "cpu" and not x.is_floating_point():
                return torch.bincount(x.reshape(-1).long(), minlength=int(bins))[: int(bins)]
            return orig_histc(x, bins=bins, min=min, max=max)

        monkeypatch.setattr(torch.cuda, "Stream", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(torch, "histc", _cpu_histc)
        monkeypatch.setattr(disp_base, "permute", cuda_token_permute_torch)
        monkeypatch.setattr(disp_base, "unpermute", cuda_token_unpermute_torch)
        monkeypatch.setattr(moe_gl, "group_gemm", _cpu_group_gemm)
        states = _make_grpo_states(n=4, prompt_len=6, resp_len=4, with_r3=False)
        plan, _, _ = _make_tree_batch(states, pack_max_length=64)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=64, advantages=[0.2, -0.1, 0.3, -0.4])
        tree_pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        assert tree_pack.seq_ctx.tree_meta is not None

        frozen_cfg = _tiny_glm53_cfg(mtp_config=MTPConfig(num_layers=1, share_weights=True, frozen=True))
        active_cfg = _tiny_glm53_cfg(mtp_config=MTPConfig(num_layers=1, share_weights=True, frozen=False))
        none_cfg = _tiny_glm53_cfg(mtp_config=None)

        validate_tree_packing_worker_config(_worker_snapshot(model_cfg=frozen_cfg))
        with pytest.raises(NotImplementedError, match="MTP"):
            validate_tree_packing_worker_config(_worker_snapshot(model_cfg=active_cfg))

        torch.manual_seed(17)
        none_model = none_cfg.build()
        none_model.init_weights()

        torch.manual_seed(17)
        frozen_model = frozen_cfg.build()
        frozen_model.init_weights()
        frozen_model.load_state_dict(none_model.state_dict(), strict=False)
        assert frozen_model.mtp_block is not None
        assert not frozen_model._mtp_training_enabled
        assert all(not p.requires_grad for p in frozen_model.mtp_block.parameters())

        loss_cfg = LogProbConfig(mode="eager")
        ctx_none = LogProbContext.build_batches(
            [loss_cfg.build({"shifted_labels": tree_pack.loss_fields["shifted_labels"]}, device="cpu")]
        )[0]
        ctx_frozen = LogProbContext.build_batches(
            [loss_cfg.build({"shifted_labels": tree_pack.loss_fields["shifted_labels"]}, device="cpu")]
        )[0]
        out_none = none_model(seq_ctx=tree_pack.seq_ctx, loss_ctx={"lm": ctx_none})
        out_frozen = frozen_model(seq_ctx=tree_pack.seq_ctx, loss_ctx={"lm": ctx_frozen})
        torch.testing.assert_close(out_frozen["loss"], out_none["loss"], atol=0, rtol=0)

        active_model = active_cfg.build()
        active_model.init_weights()
        assert active_model._mtp_training_enabled
        ctx_active = LogProbContext.build_batches(
            [loss_cfg.build({"shifted_labels": tree_pack.loss_fields["shifted_labels"]}, device="cpu")]
        )[0]
        with pytest.raises(NotImplementedError, match="MTPBlock does not support tree-packed attention"):
            active_model(seq_ctx=tree_pack.seq_ctx, loss_ctx={"lm": ctx_active})
        with pytest.raises(NotImplementedError, match="MTPBlock does not support tree-packed attention"):
            active_model._micro_batch_decoder_stack(
                hidden_states_list=[torch.zeros(1, 64, 32)],
                position_embeddings_list=[(torch.zeros(1, 64, 16), torch.zeros(1, 64, 16))],
                seq_ctx_list=[tree_pack.seq_ctx],
                router_logits_list=[{}],
                keep_router=False,
                balancing_ctx=None,
                z_ctx=None,
                nonpad_indices=torch.arange(1),
                non_pad_token=1,
                num_tokens_global=None,
                z_world_size=1,
            )


class TestPartialRolloutAndPackSpecContract:
    @pytest.mark.parametrize("loss_reduction", ["token", "sample"])
    def test_partial_rollout_token_staleness_merges_stale_prefix_and_matches_linear(self, loss_reduction: str):
        from xtuner.v1.data_proto.rl_data import calculate_group_effective_response_masks

        prompt = [3, 4, 5, 6]
        stale_shared = [15, 16, 17]
        tails = [[30, 31, 32], [33, 34, 35], [36, 37, 38], [39, 40, 41]]
        states = []
        for uid, tail in enumerate(tails):
            response = stale_shared + tail
            tokens = prompt + response
            labels = [IGNORE_IDX] * len(prompt) + response
            logprobs = [0.0] * len(prompt) + [-0.1 * (i + 1) for i in range(len(response))]
            state = _make_state(
                uid,
                prompt_ids=prompt,
                response_ids=response,
                labels=labels,
                logprobs=logprobs,
                group_id=0,
            )
            # First 3 response tokens came from model_step=0 (stale at step 3 with threshold=2);
            # last 3 tokens came from model_step=2 (fresh).
            state.response_model_steps = [0, 0, 0, 2, 2, 2]
            states.append(state)

        masks = calculate_group_effective_response_masks(states, current_train_step=3, token_stale_threshold=2)
        for state, mask in zip(states, masks):
            assert mask == [False, False, False, True, True, True]
            state.apply_response_mask(mask)
            assert state.train_meta.supervised_tokens == 3
        validate_train_group(states, task_name="partial_rl")

        advantages = [0.4, -0.2, 0.1, -0.3]
        plan, controller, _ = _make_tree_batch(states, pack_max_length=64)
        # Shared 4-token prompt + shared 3-token masked stale prefix merge into 6 shared edges + 4*3 tail edges = 18!
        assert plan.metrics["tree_packed_tokens"] == 18.0

        extra_attrs = {}
        if loss_reduction == "sample":
            extra_attrs["trial_supervised_tokens"] = controller._trial_supervised_tokens([states], plan)
            assert extra_attrs["trial_supervised_tokens"] == [3, 3, 3, 3]

        def _build(tree_packing: bool) -> ReadyPack:
            rank_plan = plan.ranks[0]
            local_states = [states[i] for i in rank_plan.global_indices]
            attrs = {
                "rollout_idx": 3,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": False,
                "tree_packing": tree_packing,
                **extra_attrs,
            }
            b = TrainBatch(
                local_states,
                rank_plan,
                attrs,
                _distillation_adapter(),
                pack_max_length=64,
                model_cfg=MODEL_CFG,
                teacher_loss_keys=[],
                distillation_config=None,
            )
            b.set_advantages([advantages[s.rollout_id] for s in local_states])
            return b.pack(rank_plan.steps[0][0], _cpu_spec())

        tree_pack = _build(True)
        lin_pack = _build(False)
        assert tree_pack.seq_ctx.tree_meta is not None
        _assert_token_conservation(states, tree_pack, lin_pack)

        tree_lp = _forward_seq_ctx(tree_pack, is_tree=True)
        lin_lp = _forward_seq_ctx(lin_pack, is_tree=False)
        loss_cfg = _policy_cfg(loss_reduction=loss_reduction)
        losses = []
        for pack, old_lp, is_tree in ((tree_pack, tree_lp, True), (lin_pack, lin_lp, False)):
            data = {
                "shifted_labels": pack.loss_fields["shifted_labels"],
                "advantages": pack.loss_fields["advantages"],
                "old_logprobs": old_lp,
                "rollout_logprobs": pack.loss_fields["rollout_logprobs"],
            }
            if "trial_grad_tokens" in pack.loss_fields:
                data["trial_grad_tokens"] = pack.loss_fields["trial_grad_tokens"]
            lctx = GRPOLossContext.build_batches([loss_cfg.build(data, device="cpu")])[0]
            model = _tiny_dense_model()
            ctx = pack.seq_ctx
            if not is_tree:
                ctx.block_mask = _linear_doc_block_mask(ctx.input_ids.shape[1], ctx.cu_seq_lens_q)
            warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
            losses.append(model(seq_ctx=ctx, loss_ctx={"lm": lctx})["loss"].detach())
        assert abs(losses[0].item() - losses[1].item()) < 1e-5

    def test_pack_spec_loss_keys_routed_experts_offload_and_unpack_rows_guard(self, monkeypatch):
        from unittest.mock import MagicMock

        from xtuner.v1.data_proto import sequence_context as sc_mod

        states = _make_grpo_states(n=4, with_r3=True)
        plan, _, _ = _make_tree_batch(states, pack_max_length=64)
        rank_plan = plan.ranks[0]
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": True,
            "tree_packing": True,
            "trial_supervised_tokens": [4, 4, 4, 4],
        }
        batch = TrainBatch(
            [states[i] for i in rank_plan.global_indices],
            rank_plan,
            attrs,
            _distillation_adapter(),
            pack_max_length=64,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, -0.1, 0.2, -0.2])

        # loss_keys=() skips unrequested fields and skips ray.get when need_routed_experts=False,
        # while keeping identical RL-forked SequenceContext layout and empty-pack dict shape.
        spy_get = MagicMock(side_effect=_ROUTE_STORE.get)
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", spy_get)
        minimal_spec = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=(), device="cpu")
        real_min = batch.pack(rank_plan.steps[0][0], minimal_spec)
        empty_min = batch.pack((), minimal_spec)
        assert spy_get.call_count == 0
        assert real_min.seq_ctx.rollout_routed_experts is None
        assert real_min.loss_fields.keys() == empty_min.loss_fields.keys()
        assert real_min.loss_fields["advantages"] is None
        assert real_min.loss_fields["rollout_logprobs"] is None
        assert "trial_grad_tokens" not in real_min.loss_fields

        full_no_r3 = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=False))
        assert torch.equal(real_min.seq_ctx.input_ids, full_no_r3.seq_ctx.input_ids)
        assert torch.equal(real_min.loss_fields["shifted_labels"], full_no_r3.loss_fields["shifted_labels"])

        # SequenceContext.to sees rollout_routed_experts=None; offload controls local shard device only.
        seen_in_to = []
        orig_to = sc_mod.SequenceContext.to

        def _spy_to(self, device):
            seen_in_to.append(self.rollout_routed_experts)
            return orig_to(self, device)

        monkeypatch.setattr(sc_mod.SequenceContext, "to", _spy_to)
        on_meta = batch.pack(
            rank_plan.steps[0][0],
            _cpu_spec(need_routed_experts=True, offload_rollout_routed_experts=False, device="meta"),
        )
        offloaded = batch.pack(
            rank_plan.steps[0][0],
            _cpu_spec(need_routed_experts=True, offload_rollout_routed_experts=True, device="meta"),
        )
        assert seen_in_to and all(v is None for v in seen_in_to)
        assert on_meta.seq_ctx.rollout_routed_experts.device.type == "meta"
        assert offloaded.seq_ctx.rollout_routed_experts.device.type == "cpu"

        with pytest.raises(NotImplementedError, match="unpack_rows"):
            batch.unpack_rows(full_no_r3, torch.zeros((1, 64)))

    def test_fallback_aware_padding_and_metrics_on_10_over_9_counterexample(self):
        # Two 5-edge samples sharing 1 edge -> 9 tree tokens, linear=10 <= pack_max_length=10.
        # Since 10/9 < 1.15, TrainBatch falls back to linear (10 tokens, 0 padding); planner must match.
        prompt = [1, 2]
        states = [
            _make_state(0, prompt_ids=prompt, response_ids=[3, 4, 5, 6], labels=[IGNORE_IDX, IGNORE_IDX, 3, 4, 5, 6]),
            _make_state(1, prompt_ids=prompt, response_ids=[7, 8, 9, 10], labels=[IGNORE_IDX, IGNORE_IDX, 7, 8, 9, 10]),
        ]
        validate_train_group(states, task_name="math")
        plan, _, _ = _make_tree_batch(states, pack_max_length=10)
        assert plan.metrics["packing/padding_tokens"] == 0
        assert plan.metrics["tree_packed_tokens"] == 10.0
        assert plan.metrics["tree_compression_ratio"] == 1.0
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=10, advantages=[0.1, 0.2])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        assert pack.seq_ctx.tree_meta is None
        assert pack.seq_ctx.num_padding == 0

    def test_drop_3d_position_ids_preserves_tree_depths(self):
        states = _make_grpo_states(n=2)
        plan, _, _ = _make_tree_batch(states, pack_max_length=64)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=64, advantages=[0.1, -0.1])
        full_pack = batch._materialize_cpu(rank_plan.steps[0][0], pad_to=64)
        assert full_pack.seq_ctx.tree_meta is not None
        expected_2d = full_pack.seq_ctx.position_ids.clone()
        # Non-root branch must have depth > 0 at segment start so rebuilding 0..seg_len-1 would differ.
        seg_starts = full_pack.seq_ctx.tree_meta.all_seg_cu_seqlens[:-1].tolist()
        assert any(int(expected_2d[0, s].item()) > 0 for s in seg_starts)
        # Simulate a 3D tree pack consumed by a 2D spec.
        full_pack.seq_ctx.position_ids = expected_2d.unsqueeze(0).expand(3, -1, -1).contiguous()
        orig_mat = batch._materialize_cpu
        batch._materialize_cpu = lambda *a, **kw: full_pack  # type: ignore[method-assign]
        try:
            spec_2d = _cpu_spec()
            assert spec_2d.position_layout == "2d"
            ready = batch.pack(rank_plan.steps[0][0], spec_2d)
        finally:
            batch._materialize_cpu = orig_mat  # type: ignore[method-assign]
        assert ready.seq_ctx.position_ids is not None
        assert ready.seq_ctx.position_ids.ndim == 2
        assert torch.equal(ready.seq_ctx.position_ids, expected_2d)

    def test_actor_worker_rollout_is_collapses_tree_segments_with_exact_parity(self):
        from xtuner.v1.rl.trainer.actor_worker import ActorWorker

        states = _make_agent_states(with_r3=False)
        plan, _, _ = _make_tree_batch(states, pack_max_length=128)
        batch, rank_plan, _ = _local_batch(states, plan, pack_max_length=128, advantages=[0.1 * i for i in range(len(states))])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec())
        assert pack.seq_ctx.tree_meta is not None
        assert pack.seq_ctx.seq_lens_q.numel() > 1

        collapsed = ActorWorker._rollout_is_num_tokens(pack.seq_ctx)
        assert collapsed.tolist() == [int(pack.seq_ctx.seq_lens_q.sum().item())]

        cfg = _policy_cfg(
            rollout_is=RolloutImportanceSampling(
                rollout_is_level="token",
                rollout_is_mode="both",
                rollout_is_threshold=(1.5, 0.5),
                rollout_is_mask_threshold=(1.4, 0.6),
            )
        )
        data = {
            "shifted_labels": pack.loss_fields["shifted_labels"],
            "advantages": pack.loss_fields["advantages"],
            "old_logprobs": pack.loss_fields["rollout_logprobs"] + 0.15,
            "rollout_logprobs": pack.loss_fields["rollout_logprobs"],
        }
        ctx_seg = cfg.build(data, device="cpu")
        ctx_flat = cfg.build(data, device="cpu")
        assert ctx_seg is not None and ctx_flat is not None
        m_seg, is_seg = ctx_seg.compute_rollout_is(None, pack.seq_ctx.seq_lens_q)
        m_flat, is_flat = ctx_flat.compute_rollout_is(None, collapsed)
        torch.testing.assert_close(ctx_flat.loss_kwargs.is_weights, ctx_seg.loss_kwargs.is_weights)
        assert torch.equal(ctx_flat.loss_kwargs.shifted_labels, ctx_seg.loss_kwargs.shifted_labels)
        assert abs(m_flat["mismatch/mismatch_kl"] - m_seg["mismatch/mismatch_kl"]) < 1e-6
        assert abs(is_flat["mismatch/rollout_is_mean"] - is_seg["mismatch/rollout_is_mean"]) < 1e-6

    def test_worker_linear_attention_guards_and_tree_compile_relaxation(self):
        from xtuner.v1.model import Qwen3Dense8BConfig, Qwen3MoE30BA3Config
        from xtuner.v1.module.attention import GatedDeltaNetConfig
        from xtuner.v1.rl.trainer.worker import _relax_tree_compile_cfg

        bad_conv = SimpleNamespace(
            linear_attention=GatedDeltaNetConfig(
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_dim=3,
                hidden_act="silu",
                rms_norm_eps=1e-6,
            )
        )
        with pytest.raises(NotImplementedError, match="4-tap"):
            validate_tree_packing_worker_config(_worker_snapshot(model_cfg=bad_conv))

        bad_act = SimpleNamespace(
            linear_attention=GatedDeltaNetConfig(
                num_value_heads=4,
                num_key_heads=2,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_dim=4,
                hidden_act="gelu",
                rms_norm_eps=1e-6,
            )
        )
        with pytest.raises(NotImplementedError, match="silu/swish"):
            validate_tree_packing_worker_config(_worker_snapshot(model_cfg=bad_act))

        bad_sp = SimpleNamespace(
            linear_attention=SimpleNamespace(conv_kernel_size=4, hidden_act="silu", sp_impl="fla")
        )
        with pytest.raises(NotImplementedError, match="sp_impl"):
            validate_tree_packing_worker_config(_worker_snapshot(model_cfg=bad_sp))

        dense_cfg = Qwen3Dense8BConfig()
        _relax_tree_compile_cfg(dense_cfg)
        assert isinstance(dense_cfg.compile_cfg, dict)
        assert (
            dense_cfg.compile_cfg["xtuner.v1.module.decoder_layer.dense_decoder_layer.DenseDecoderLayer.forward"][
                "fullgraph"
            ]
            is False
        )

        moe_cfg = Qwen3MoE30BA3Config()
        _relax_tree_compile_cfg(moe_cfg)
        assert isinstance(moe_cfg.compile_cfg, dict)
        assert (
            moe_cfg.compile_cfg["xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward"][
                "fullgraph"
            ]
            is False
        )
        assert (
            moe_cfg.compile_cfg["xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._pre_moe_forward"][
                "fullgraph"
            ]
            is False
        )


# ---------------------------------------------------------------------------
# Tree packing R3 digest planner/materializer isomorphism
# ---------------------------------------------------------------------------


def _route_rows_from_scalars(values: list[int]) -> np.ndarray:
    rows = np.repeat(np.asarray(values, dtype=np.uint16)[:, None, None], NUM_LAYERS, axis=1)
    return np.repeat(rows, TOPK, axis=2)


def _make_r3_digest_state(
    uid: int,
    tokens: list[int],
    labels: list[int],
    routes: np.ndarray | None,
    *,
    group_id: int = 0,
    prompt_len: int | None = None,
):
    prompt_ids = tokens[: (prompt_len if prompt_len is not None else 1)]
    response_ids = tokens[len(prompt_ids) :]
    state = _make_state(
        uid,
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        labels=labels,
        routed_experts=_ROUTE_STORE.put(routes) if routes is not None else None,
        tokens=tokens,
        group_id=group_id,
    )
    if routes is not None:
        state.route_block_hashes = compute_route_block_hashes(routes)
    return state


def _pack_tree_states(
    states: list[RolloutState],
    *,
    pack_max_length: int,
    need_routed_experts: bool,
):
    plan, _, _ = _make_tree_batch(states, pack_max_length=pack_max_length)
    rank_plan = plan.ranks[0]
    local_states = [states[index] for index in rank_plan.global_indices]
    attrs = {
        "rollout_idx": 0,
        "use_3d_position_ids": False,
        "pack_loss_keys": [],
        "has_routed_experts": any(state.routed_experts is not None for state in local_states),
        "tree_packing": True,
    }
    batch = TrainBatch(
        local_states,
        rank_plan,
        attrs,
        _distillation_adapter(),
        pack_max_length=pack_max_length,
        model_cfg=MODEL_CFG,
        teacher_loss_keys=[],
        distillation_config=None,
    )
    spec = _cpu_spec(need_routed_experts=need_routed_experts)
    packs = [batch.pack(tuple(pack_indices), spec) for pack_indices in rank_plan.steps[0]]
    actual_tokens = 0
    for pack in packs:
        meta = pack.seq_ctx.tree_meta
        real_tokens = meta.num_real_tokens if meta is not None else sum(pack.lengths)
        assert real_tokens <= pack_max_length
        if meta is not None:
            assert pack.seq_ctx.input_ids is not None
            assert bool((pack.seq_ctx.input_ids[0, :real_tokens] >= 0).all())
        actual_tokens += real_tokens
    return plan, packs, actual_tokens


class TestTreePackDigestPlannerMaterializer:
    def test_codex_three_sample_r3_block_digest_counterexample(self):
        tokens = [1] * 65
        routes_a = np.zeros((64, NUM_LAYERS, TOPK), dtype=np.uint16)
        routes_b = np.zeros((64, NUM_LAYERS, TOPK), dtype=np.uint16)
        routes_b[3] = 1
        routes_c = np.zeros((64, NUM_LAYERS, TOPK), dtype=np.uint16)
        labels_a = [IGNORE_IDX] * 65
        labels_a[1] = 1
        labels_b = [IGNORE_IDX] * 65
        labels_b[1] = 1
        labels_c = [IGNORE_IDX] * 65
        labels_c[64] = 1
        states = [
            _make_r3_digest_state(0, tokens, labels_a, routes_a),
            _make_r3_digest_state(1, tokens, labels_b, routes_b),
            _make_r3_digest_state(2, tokens, labels_c, routes_c),
        ]
        plan, packs, actual_tokens = _pack_tree_states(states, pack_max_length=128, need_routed_experts=True)
        assert plan.metrics["tree_packed_tokens"] == 128.0
        assert len(packs) == 1
        assert packs[0].seq_ctx.tree_meta is not None
        assert packs[0].seq_ctx.tree_meta.num_real_tokens == actual_tokens == 128

    def test_claude_lab_five_sample_r3_block_digest_counterexample(self):
        raw = [
            ([2, 2, 2, 1, 1, 0, 0, 0], [-100, -100, 2, 1, -100, -100, 0, -100], [3, 0, 2, 0, 0, 1, 3]),
            ([2, 2, 1, 2, 1, 1, 0], [-100, -100, 1, -100, 1, -100, 0], [3, 0, 3, 3, 2, 3]),
            ([2, 2, 1, 2, 1, 1, 0], [-100, -100, -100, 2, 1, 1, 0], [3, 0, 3, 3, 2, 3]),
            ([2, 2, 1, 2, 1, 1], [-100, -100, -100, 2, -100, 1], [3, 0, 3, 3, 2]),
            ([2, 2, 1, 2, 1, 1], [-100, -100, 1, -100, -100, -100], [3, 0, 3, 3, 2]),
        ]
        states = [
            _make_r3_digest_state(uid, tokens, labels, _route_rows_from_scalars(routes))
            for uid, (tokens, labels, routes) in enumerate(raw)
        ]
        plan, packs, actual_tokens = _pack_tree_states(states, pack_max_length=21, need_routed_experts=True)
        assert plan.metrics["tree_packed_tokens"] == 21.0
        assert len(packs) == 1
        assert packs[0].seq_ctx.tree_meta is not None
        assert packs[0].seq_ctx.tree_meta.num_real_tokens == actual_tokens == 21

    def test_randomized_planner_materializer_digest_isomorphism(self):
        rng = np.random.default_rng(20261230)
        for case_idx in range(500):
            num_samples = int(rng.integers(1, 5))
            prompt_len = int(rng.integers(1, 20))
            if case_idx % 7 == 0:
                prompt_len = int(rng.integers(60, 72))
            prompt = rng.integers(2, 12, size=prompt_len).tolist()
            shared_resp = rng.integers(2, 6, size=4).tolist()
            dual_supervision = rng.random() < 0.55
            use_digest = rng.random() < 0.65

            tokens_list: list[list[int]] = []
            for _ in range(num_samples):
                resp_len = int(rng.integers(2, 12))
                share_len = int(rng.integers(0, min(len(shared_resp), resp_len) + 1))
                resp = shared_resp[:share_len]
                resp = resp + rng.integers(2, 12, size=resp_len - share_len).tolist()
                tokens_list.append(prompt + resp)

            shared_edge = None
            if dual_supervision:
                min_len = min(len(tokens) for tokens in tokens_list)
                shared_edge = int(rng.integers(0, max(1, min_len - 1)))
            labels_list: list[list[int]] = []
            for tokens in tokens_list:
                labels = [IGNORE_IDX] * len(tokens)
                if shared_edge is not None and shared_edge < len(tokens) - 1 and rng.random() < 0.8:
                    labels[shared_edge + 1] = tokens[shared_edge + 1]
                keep_prob = float(rng.uniform(0.15, 0.85))
                for edge in range(len(tokens) - 1):
                    if labels[edge + 1] != IGNORE_IDX:
                        continue
                    is_prompt_edge = edge < prompt_len - 1
                    if rng.random() < (0.15 if is_prompt_edge else keep_prob):
                        labels[edge + 1] = tokens[edge + 1]
                labels_list.append(labels)

            routes_list: list[np.ndarray | None] = []
            for tokens in tokens_list:
                if not use_digest:
                    routes_list.append(None)
                    continue
                routes = _r3_rows(tokens).astype(np.uint16)
                if rng.random() < 0.55 and len(routes) > 0:
                    offset = int(rng.integers(0, len(routes)))
                    delta = int(rng.integers(1, N_EXPERTS))
                    routes[offset] = ((routes[offset].astype(np.int64) + delta) % N_EXPERTS).astype(np.uint16)
                routes_list.append(routes)

            states = []
            for uid, (tokens, labels, routes) in enumerate(zip(tokens_list, labels_list, routes_list)):
                state_prompt_len = min(prompt_len, len(tokens) - 1)
                states.append(
                    _make_r3_digest_state(
                        uid,
                        tokens,
                        labels,
                        routes,
                        group_id=int(rng.integers(0, 2)),
                        prompt_len=state_prompt_len,
                    )
                )
            data_lengths = [len(tokens) - 1 for tokens in tokens_list]
            max_len = max(data_lengths)
            pack_max_length = max_len + int(rng.integers(0, max_len + 1))
            need_routed_experts = use_digest and rng.random() < 0.85
            plan, _, actual_tokens = _pack_tree_states(
                states, pack_max_length=pack_max_length, need_routed_experts=need_routed_experts
            )
            assert plan.metrics["tree_packed_tokens"] == float(actual_tokens), f"case {case_idx}"
            assert actual_tokens <= pack_max_length * int(plan.metrics["packing/num_packs"]), f"case {case_idx}"

    def test_mixed_batch_none_routed_subpack_with_has_routed_experts_true(self):
        states = _make_grpo_states(n=2, with_r3=False)
        plan, _, _ = _make_tree_batch(states, pack_max_length=32)
        rank_plan = plan.ranks[0]
        local_states = [states[index] for index in rank_plan.global_indices]
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": True,
            "tree_packing": True,
        }
        batch = TrainBatch(
            local_states,
            rank_plan,
            attrs,
            _distillation_adapter(),
            pack_max_length=32,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, -0.2])
        pack = batch.pack(rank_plan.steps[0][0], _cpu_spec(need_routed_experts=True))
        assert pack.seq_ctx.tree_meta is not None
        assert pack.seq_ctx.rollout_routed_experts is None

    def test_mixed_batch_none_routed_linear_fallback_with_padding(self):
        # Two unrouted samples with distinct roots (2 edges each) fall back to linear in capacity 8
        # while batch attrs["has_routed_experts"]=True; padding must NOT attach a lone route sentinel.
        s0 = _make_r3_digest_state(0, [1, 2, 3], [IGNORE_IDX, 2, 3], None, group_id=0, prompt_len=1)
        s1 = _make_r3_digest_state(1, [9, 8, 7], [IGNORE_IDX, 8, 7], None, group_id=0, prompt_len=1)
        rank_plan = RankPlan(global_indices=(0, 1), steps=(((0, 1),),))
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": True,
            "tree_packing": True,
        }
        batch = TrainBatch(
            [s0, s1],
            rank_plan,
            attrs,
            _distillation_adapter(),
            pack_max_length=8,
            model_cfg=MODEL_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, -0.2])
        pack = batch.pack((0, 1), _cpu_spec(need_routed_experts=True))
        assert pack.seq_ctx.tree_meta is None
        assert pack.seq_ctx.input_ids is not None and pack.seq_ctx.input_ids.shape == (1, 8)
        assert pack.seq_ctx.rollout_routed_experts is None
        # Empty dummy all-padding slot must still synthesize routed-expert padding.
        dummy = batch.pack((), _cpu_spec(need_routed_experts=True))
        assert dummy.seq_ctx.rollout_routed_experts is not None
        assert dummy.seq_ctx.rollout_routed_experts.shape == (8, NUM_LAYERS, TOPK)
