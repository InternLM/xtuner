"""Multimodal tree packing: atomic image-span R3 digests and ViT unique-image dedup."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.ops.tree_packing import pack_samples_to_tree
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import GRPOLossConfig
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch

IGNORE_IDX = -100
IMG = 55
VID = 56
NUM_LAYERS, TOPK, N_EXPERTS = 2, 2, 8
MODEL_CFG = SimpleNamespace(n_routed_experts=N_EXPERTS, num_hidden_layers=NUM_LAYERS, num_experts_per_tok=TOPK)
VLM_CFG = SimpleNamespace(
    image_token_id=IMG,
    video_token_id=VID,
    vision_config=SimpleNamespace(spatial_merge_size=2),
    text_config=MODEL_CFG,
    n_routed_experts=N_EXPERTS,
    num_hidden_layers=NUM_LAYERS,
    num_experts_per_tok=TOPK,
)
PROMPT = [1, IMG, IMG, IMG, IMG, 2]
GRID = np.array([[1, 4, 4]], dtype=np.int64)  # 16 patches -> 4 merged visual tokens
PIXEL_DATA = torch.arange(16 * 3, dtype=torch.float32).reshape(16, 3)


class _RouteStore:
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
def _patch_ray_get(monkeypatch):
    monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", _ROUTE_STORE.get)


def _route_block_hashes(routes: np.ndarray, lengths: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    canonical = np.ascontiguousarray(routes, dtype=np.uint16)
    blocks = []
    cursor = 0
    for blk_len in lengths:
        block = canonical[cursor : cursor + blk_len]
        digest = int.from_bytes(hashlib.blake2b(np.ascontiguousarray(block).tobytes(), digest_size=8).digest(), "little")
        blocks.append((blk_len, digest))
        cursor += blk_len
    assert cursor == canonical.shape[0]
    return tuple(blocks)


def _policy_cfg() -> GRPOLossConfig:
    policy = {"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2, "clip_ratio_c": 3.0}
    return GRPOLossConfig(policy_loss_cfg=policy, mode="eager")


def _worker_snapshot(model_cfg=VLM_CFG):
    return SimpleNamespace(
        optimizer_steps=1,
        pack_strategy="tree",
        pack_seed=None,
        pack_extra_buffer_size=1000,
        critic_cfg=None,
        distillation_config=None,
        train_teacher_manager_config=None,
        model_cfg=model_cfg,
        loss_cfg=_policy_cfg(),
    )


def _mm_state(
    uid: int,
    *,
    response: list[int],
    routes: np.ndarray,
    hashes: tuple[tuple[int, int], ...],
    prompt: list[int] = PROMPT,
    position_ids: np.ndarray | None = None,
    group_id: int = 0,
) -> RolloutState:
    tokens = list(prompt) + list(response)
    labels = [IGNORE_IDX] * len(prompt) + list(response)
    logprobs = [0.0] * len(prompt) + [-0.1] * len(response)
    state = RolloutState(
        rollout_id=uid,
        group_id=group_id,
        message=[{"role": "user", "content": "prompt"}],
        prompt_ids=list(prompt),
        response_ids=list(response),
        response="resp",
        logprobs=logprobs,
        reward={"score": 1.0},
        status=Status.COMPLETED,
        finish_reason="stop",
        position_ids=position_ids,
        mm_info={
            "pixel_values": PIXEL_DATA.clone(),
            "image_grid_thw": GRID.copy(),
            "num_img_tokens": [16],
            "mm_token_type_ids": np.array([[0, 1, 1, 1, 1, 0]], dtype=np.int64),
        },
        input_ids=tokens,
        labels=labels,
    )
    state.response_model_steps = [1] * len(response)
    state.set_training_fields(input_ids=tokens, labels=labels, logprobs=logprobs)
    state.routed_experts = _ROUTE_STORE.put(routes)
    state.route_block_hashes = hashes
    return state


def _mm_routes(mid_image_mismatch: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    prompt_rows = rng.integers(0, N_EXPERTS, size=(5, NUM_LAYERS, TOPK), dtype=np.uint16)
    resp_a = rng.integers(0, N_EXPERTS, size=(2, NUM_LAYERS, TOPK), dtype=np.uint16)
    resp_b = rng.integers(0, N_EXPERTS, size=(2, NUM_LAYERS, TOPK), dtype=np.uint16)
    a = np.concatenate([prompt_rows, resp_a], axis=0)
    b = np.concatenate([prompt_rows.copy(), resp_b], axis=0)
    if mid_image_mismatch:
        a[4] = (a[4] + 1) % N_EXPERTS
    return a, b


def _build_batch(states: list[RolloutState], plan, pack_max_length: int) -> tuple[TrainBatch, RankPlan]:
    rank_plan = plan.ranks[0]
    batch = TrainBatch(
        [states[i] for i in rank_plan.global_indices],
        rank_plan,
        {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": True,
            "tree_packing": True,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=VLM_CFG,
        teacher_loss_keys=[],
        distillation_config=None,
    )
    batch.set_advantages([0.2, -0.2][: len(states)])
    return batch, rank_plan


def _random_pixel_payload(rng: np.random.Generator, patches: int) -> torch.Tensor:
    values = rng.integers(0, 1 << 20, size=(patches, 3)).astype(np.float32)
    return torch.from_numpy(values)


def _route_block_lengths(num_edges: int, block_size: int) -> tuple[int, ...]:
    lengths: list[int] = []
    remaining = num_edges
    while remaining > 0:
        take = min(block_size, remaining)
        lengths.append(int(take))
        remaining -= take
    return tuple(lengths)


class TestMultimodalAtomicRouteDigest:
    def test_matching_image_block_digest_unlocks_tree_capacity_and_dedup(self):
        routes_a, routes_b = _mm_routes(mid_image_mismatch=False)
        # Blocks: [0,1) shared text, [1,5) image-overlapping and shared, [5,7) response-specific.
        hashes_a = _route_block_hashes(routes_a, (1, 4, 2))
        hashes_b = _route_block_hashes(routes_b, (1, 4, 2))
        assert hashes_a[:2] == hashes_b[:2] and hashes_a[2] != hashes_b[2]
        states = [
            _mm_state(0, response=[20, 21], routes=routes_a, hashes=hashes_a),
            _mm_state(1, response=[30, 31], routes=routes_b, hashes=hashes_b),
        ]
        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 10, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 9.0
        assert plan.metrics["tree_linear_tokens"] == 14.0
        assert plan.metrics["tree_linear_mm_patches"] == 32.0
        assert plan.metrics["tree_packed_mm_patches"] == 16.0

        # Without the digest, routed-expert samples retain the linear capacity lock (2 packs).
        for state in states:
            state.route_block_hashes = None
        plan_unchecked = TrainingController(workers=[object()])._build_pack_plan(
            states, 10, _worker_snapshot(), data_replicate_size=1
        )
        assert plan_unchecked.metrics["tree_pack_count"] == 2.0

    def test_mid_image_route_divergence_forks_at_image_start_and_dedups_vit(self):
        routes_a, routes_b = _mm_routes(mid_image_mismatch=True)
        # Same image-overlapping block partition, but route row 4 (inside span [1,5)) differs.
        hashes_a = _route_block_hashes(routes_a, (1, 4, 2))
        hashes_b = _route_block_hashes(routes_b, (1, 4, 2))
        assert hashes_a[1] != hashes_b[1]
        states = [
            _mm_state(0, response=[20, 21], routes=routes_a, hashes=hashes_a),
            _mm_state(1, response=[30, 31], routes=routes_b, hashes=hashes_b),
        ]
        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 13, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] == 13.0
        assert plan.metrics["tree_packed_mm_patches"] == 32.0

        # Direct materializer: R3 divergence inside the image atomically rewinds two copies.
        tokens = PROMPT + [20, 21]
        tokens_b = PROMPT + [30, 31]
        out = pack_samples_to_tree(
            [torch.tensor(tokens), torch.tensor(tokens_b)],
            [
                torch.tensor([IGNORE_IDX] * len(PROMPT) + [20, 21]),
                torch.tensor([IGNORE_IDX] * len(PROMPT) + [30, 31]),
            ],
            32,
            advantages_list=[0.2, -0.2],
            routed_experts_list=[torch.from_numpy(routes_a), torch.from_numpy(routes_b)],
            image_spans_list=[[(1, 5, "shared-img")], [(1, 5, "shared-img")]],
            mm_token_type_ids_list=[
                torch.tensor([[0, 1, 1, 1, 1, 0, 0]]),
                torch.tensor([[0, 1, 1, 1, 1, 0, 0]]),
            ],
            loss_reduction="token",
        )
        assert len(out.surviving_images) == 2
        assert out.tree_meta.num_real_tokens == 13
        actual_tree_patches = len(out.surviving_images) * int(GRID.prod())
        assert plan.metrics["tree_packed_tokens"] >= out.tree_meta.num_real_tokens
        assert plan.metrics["tree_packed_mm_patches"] >= actual_tree_patches

        batch, rank_plan = _build_batch(states, plan, pack_max_length=13)
        pack = batch.pack(rank_plan.steps[0][0], PackSpec(need_visual=True, need_routed_experts=True, device="cpu"))
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None and ctx.tree_meta.num_real_tokens == 13
        # Two surviving LLM image spans share one unique ViT image.
        assert ctx.pixel_values is not None and ctx.pixel_values.shape == (16, 3)
        assert ctx.image_grid_thw is not None and ctx.image_grid_thw.tolist() == [[1, 4, 4]]
        assert ctx.num_img_tokens == [[16]]
        assert ctx.visual_feature_indices is not None
        assert ctx.visual_feature_indices.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
        assert int((ctx.mm_token_type_ids == 1).sum().item()) == 8
        assert ctx.visual_feature_indices.numel() == 8
        # Planned unique-patch load is conservative (never below the real unique ViT work).
        unique_vit_patches = int((ctx.image_grid_thw.prod(dim=-1) // 4).sum().item()) * 4
        assert plan.metrics["tree_packed_mm_patches"] >= unique_vit_patches

    def test_codex_p1_capacity_14_keeps_tree_pack_and_vit_dedup(self):
        # total_tokens=14 <= pack_max_length=14 and 14/13 < 1.15 triggered a false linear
        # fallback when has_image_dedup only compared surviving LLM spans instead of unique img_keys.
        routes_a, routes_b = _mm_routes(mid_image_mismatch=True)
        hashes_a = _route_block_hashes(routes_a, (1, 4, 2))
        hashes_b = _route_block_hashes(routes_b, (1, 4, 2))
        states = [
            _mm_state(0, response=[20, 21], routes=routes_a, hashes=hashes_a),
            _mm_state(1, response=[30, 31], routes=routes_b, hashes=hashes_b),
        ]
        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 14, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_linear_tokens"] == 14.0
        assert plan.metrics["tree_packed_tokens"] == 13.0

        batch, rank_plan = _build_batch(states, plan, pack_max_length=14)
        pack = batch.pack(rank_plan.steps[0][0], PackSpec(need_visual=True, need_routed_experts=True, device="cpu"))
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None and ctx.tree_meta.num_real_tokens == 13
        assert ctx.pixel_values is not None and ctx.pixel_values.shape == (16, 3)
        assert ctx.image_grid_thw is not None and ctx.image_grid_thw.shape[0] == 1
        assert ctx.image_grid_thw.tolist() == [[1, 4, 4]]
        assert ctx.num_img_tokens == [[16]]
        assert ctx.visual_feature_indices is not None
        assert ctx.visual_feature_indices.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
        assert int((ctx.mm_token_type_ids == 1).sum().item()) == 8

    def test_combined_3d_mrope_and_route_digest_folding(self):
        # 3D MRoPE positions are identical inside the shared image; only response positions differ.
        full_len = len(PROMPT) + 2 - 1  # 7 edges
        base_pos = np.tile(np.arange(full_len, dtype=np.int64), (3, 1, 1))
        base_pos[1, 0, 1:5] = np.array([10, 11, 12, 13])  # same image mrope coords in both samples
        base_pos[2, 0, 1:5] = np.array([20, 21, 22, 23])
        pos_a = base_pos.copy()
        pos_b = base_pos.copy()
        pos_a[0, 0, 5:] = [100, 101]
        pos_b[0, 0, 5:] = [200, 201]
        routes_a, routes_b = _mm_routes(mid_image_mismatch=False)
        hashes_a = _route_block_hashes(routes_a, (1, 4, 2))
        hashes_b = _route_block_hashes(routes_b, (1, 4, 2))
        states = [
            _mm_state(0, response=[20, 21], routes=routes_a, hashes=hashes_a, position_ids=pos_a),
            _mm_state(1, response=[30, 31], routes=routes_b, hashes=hashes_b, position_ids=pos_b),
        ]
        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 10, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] == 1.0
        # Image span still shared once: 5 prefix nodes + 2+2 branch nodes = 9 tokens.
        assert plan.metrics["tree_packed_tokens"] == 9.0
        assert plan.metrics["tree_packed_mm_patches"] == 16.0

        # Diverging MRoPE inside the image must also fork atomically at image start s=1.
        pos_b_img = pos_b.copy()
        pos_b_img[1, 0, 3] = 999
        states_div = [
            _mm_state(0, response=[20, 21], routes=routes_a, hashes=hashes_a, position_ids=pos_a),
            _mm_state(1, response=[30, 31], routes=routes_b, hashes=hashes_b, position_ids=pos_b_img),
        ]
        plan_div = TrainingController(workers=[object()])._build_pack_plan(
            states_div, 13, _worker_snapshot(), data_replicate_size=1
        )
        assert plan_div.metrics["tree_packed_tokens"] == 13.0
        assert plan_div.metrics["tree_packed_mm_patches"] == 32.0


class TestMultimodalPlannerMaterializerIsomorphism:
    def test_randomized_mm_tree_r3_dual_supervision_differential_200(self):
        rng = np.random.default_rng(20261230)
        grid_options = [(1, 2, 2), (1, 2, 4), (1, 4, 4)]
        num_tree_packs = 0
        num_dedup_packs = 0
        num_mrope_cases = 0
        for case_idx in range(200):
            num_samples = int(rng.integers(2, 5))
            num_imgs = int(rng.integers(1, 3))
            grids = [grid_options[int(rng.integers(0, len(grid_options)))] for _ in range(num_imgs)]

            text_segments: list[list[int]] = []
            for seg in range(num_imgs + 1):
                seg_len = int(rng.integers(2, 5)) if seg == 0 else int(rng.integers(1, 4))
                text_segments.append([int(v) for v in rng.integers(2, 12, size=seg_len)])
            prompt_base: list[int] = []
            image_positions: list[tuple[int, int]] = []
            for slot in range(num_imgs):
                prompt_base.extend(text_segments[slot])
                span_len = int(grids[slot][0] * grids[slot][1] * grids[slot][2]) // 4
                start = len(prompt_base)
                prompt_base.extend([IMG] * span_len)
                image_positions.append((start, len(prompt_base)))
            prompt_base.extend(text_segments[-1])
            prompt_len = len(prompt_base)
            mm_mask = np.zeros((1, prompt_len), dtype=np.int64)
            for start, end in image_positions:
                mm_mask[0, start:end] = 1

            prompts: list[list[int]] = []
            for _ in range(num_samples):
                prompt = list(prompt_base)
                if rng.random() < 0.4:
                    for pos in range(2, prompt_len):
                        if mm_mask[0, pos] == 1:
                            continue
                        if rng.random() < 0.25:
                            prompt[pos] = int(rng.integers(2, 12))
                prompts.append(prompt)

            shared_bank = [int(v) for v in rng.integers(20, 50, size=int(rng.integers(0, 5)))]
            responses: list[list[int]] = []
            tokens_list: list[list[int]] = []
            labels_list: list[list[int]] = []
            for idx in range(num_samples):
                resp_len = int(rng.integers(2, 8))
                share = min(len(shared_bank), resp_len)
                if share > 0 and rng.random() < 0.7:
                    resp = shared_bank[:share] + [int(v) for v in rng.integers(20, 50, size=resp_len - share)]
                else:
                    resp = [int(v) for v in rng.integers(20, 50, size=resp_len)]
                tokens = prompts[idx] + resp
                labels = [IGNORE_IDX] * len(tokens)
                for j, tok in enumerate(resp):
                    labels[prompt_len + j] = tok
                if rng.random() < 0.6:
                    for _ in range(int(rng.integers(1, 3))):
                        t = int(rng.integers(0, max(1, prompt_len - 1)))
                        if t + 1 < prompt_len:
                            labels[t + 1] = tokens[t + 1]
                responses.append(resp)
                tokens_list.append(tokens)
                labels_list.append(labels)

            common_prefix = min(len(tok) for tok in tokens_list)
            for pos in range(common_prefix):
                first = tokens_list[0][pos]
                if any(tokens[pos] != first for tokens in tokens_list[1:]):
                    common_prefix = pos
                    break
            assert common_prefix >= 2
            dual_edge = int(rng.integers(0, common_prefix - 1))
            for idx in range(num_samples):
                labels_list[idx][dual_edge + 1] = tokens_list[idx][dual_edge + 1]

            patches_list = [int(g[0] * g[1] * g[2]) for g in grids]
            shared_payloads = [_random_pixel_payload(rng, patches) for patches in patches_list]
            image_grid_thw = np.array(grids, dtype=np.int64)
            total_patches = sum(patches_list)
            sample_mm_infos: list[dict] = []
            for _ in range(num_samples):
                payloads: list[torch.Tensor] = []
                for slot, patches in enumerate(patches_list):
                    if rng.random() < 0.7:
                        payloads.append(shared_payloads[slot])
                    else:
                        payloads.append(_random_pixel_payload(rng, patches))
                sample_mm_infos.append(
                    {
                        "pixel_values": torch.cat(payloads, dim=0),
                        "image_grid_thw": image_grid_thw.copy(),
                        "num_img_tokens": [total_patches],
                        "mm_token_type_ids": mm_mask.copy(),
                    }
                )

            max_edges = max(len(tok) - 1 for tok in tokens_list)
            base_routes = rng.integers(0, N_EXPERTS, size=(max_edges, NUM_LAYERS, TOPK), dtype=np.uint16)
            routes_list: list[np.ndarray] = []
            for tokens in tokens_list:
                n_edges = len(tokens) - 1
                routes = base_routes[:n_edges].copy()
                if rng.random() < 0.6:
                    n_mut = int(rng.integers(1, min(3, n_edges) + 1))
                    for pos in rng.choice(n_edges, size=n_mut, replace=False).tolist():
                        delta = int(rng.integers(1, N_EXPERTS))
                        routes[int(pos)] = ((routes[int(pos)].astype(np.int64) + delta) % N_EXPERTS).astype(np.uint16)
                routes_list.append(routes)
            block_size = int(rng.integers(1, 6))
            hashes_list = [
                _route_block_hashes(routes, _route_block_lengths(int(routes.shape[0]), block_size))
                for routes in routes_list
            ]

            use_mrope = bool(rng.random() < 0.55)
            prompt_only_pos = bool(rng.random() < 0.3)
            position_ids_list: list[np.ndarray | None] = []
            if use_mrope:
                row_axis = np.arange(max_edges, dtype=np.int64)
                base_pos = np.stack(
                    [row_axis, row_axis // 2, row_axis + 3],
                    axis=0,
                )[:, None, :]
                for tokens in tokens_list:
                    n_edges = len(tokens) - 1
                    pos_len = prompt_len if prompt_only_pos else n_edges
                    pos = base_pos[:, :, :pos_len].copy()
                    if rng.random() < 0.5:
                        mut_pos = int(rng.integers(0, pos_len))
                        axis = int(rng.integers(0, 3))
                        pos[axis, 0, mut_pos] += int(rng.integers(1, 5))
                    position_ids_list.append(pos)
            else:
                position_ids_list = [None] * num_samples
            use_3d_attr = use_mrope

            group_ids = [int(rng.integers(0, 2)) for _ in range(num_samples)]
            states: list[RolloutState] = []
            for idx in range(num_samples):
                prompt = prompts[idx]
                resp = responses[idx]
                tokens = tokens_list[idx]
                labels = labels_list[idx]
                logprobs = [0.0] * prompt_len + [-0.1] * len(resp)
                state = RolloutState(
                    rollout_id=idx,
                    group_id=group_ids[idx],
                    message=[{"role": "user", "content": "prompt"}],
                    prompt_ids=list(prompt),
                    response_ids=list(resp),
                    response="resp",
                    logprobs=logprobs,
                    reward={"score": 1.0},
                    status=Status.COMPLETED,
                    finish_reason="stop",
                    position_ids=position_ids_list[idx],
                    mm_info=sample_mm_infos[idx],
                    input_ids=list(tokens),
                    labels=list(labels),
                )
                state.response_model_steps = [1] * len(resp)
                state.set_training_fields(input_ids=list(tokens), labels=list(labels), logprobs=logprobs)
                state.routed_experts = _ROUTE_STORE.put(routes_list[idx])
                state.route_block_hashes = hashes_list[idx]
                states.append(state)

            max_len = max(len(tok) - 1 for tok in tokens_list)
            if rng.random() < 0.35:
                pack_max_length = max_len
            else:
                pack_max_length = max_len + int(rng.integers(0, max_len + 1))

            plan = TrainingController(workers=[object()])._build_pack_plan(
                states, pack_max_length, _worker_snapshot(), data_replicate_size=1
            )
            rank_plan = plan.ranks[0]
            local_states = [states[i] for i in rank_plan.global_indices]
            batch = TrainBatch(
                local_states,
                rank_plan,
                {
                    "rollout_idx": 0,
                    "use_3d_position_ids": use_3d_attr,
                    "pack_loss_keys": ["rollout_logprobs"],
                    "has_routed_experts": True,
                    "tree_packing": True,
                },
                DistillationTrainerAdapter(None),
                pack_max_length=pack_max_length,
                model_cfg=VLM_CFG,
                teacher_loss_keys=[],
                distillation_config=None,
            )
            batch.set_advantages([0.2 if i % 2 == 0 else -0.2 for i in range(len(local_states))])
            spec = PackSpec(need_visual=True, need_routed_experts=True, device="cpu")
            actual_tokens = 0
            pack_count = 0
            for step in rank_plan.steps:
                for pack_indices in step:
                    if not pack_indices:
                        continue
                    pack = batch.pack(pack_indices, spec)
                    meta = pack.seq_ctx.tree_meta
                    real_tokens = meta.num_real_tokens if meta is not None else sum(pack.lengths)
                    assert real_tokens <= pack_max_length, f"case {case_idx}: {real_tokens} > {pack_max_length}"
                    actual_tokens += real_tokens
                    pack_count += 1
                    if meta is not None:
                        num_tree_packs += 1
                    if pack.seq_ctx.visual_feature_indices is not None:
                        num_dedup_packs += 1
            num_mrope_cases += int(use_mrope)
            planned_tokens = int(plan.metrics["tree_packed_tokens"])
            assert actual_tokens == planned_tokens, (
                f"case {case_idx}: actual {actual_tokens} != planned {planned_tokens} "
                f"(pack_max_length={pack_max_length}, use_mrope={use_mrope}, use_3d={use_3d_attr})"
            )
            assert actual_tokens <= pack_max_length * pack_count, f"case {case_idx}"
        assert num_tree_packs > 0
        assert num_dedup_packs > 0
        assert num_mrope_cases > 0

    def test_supervised_image_span_selects_oldest_matching_branch(self):
        # Codex P1 regression: when edge 0 of an atomic image span [1, 3) is supervised,
        # planner must match the oldest eligible sibling (matching tree_packing.py:1443's
        # iter(bucket)) instead of the newest sibling; otherwise capacity 10 plans 10 while
        # materialization requires 11 and raises ValueError.
        grid = np.array([[1, 2, 4]], dtype=np.int64)  # 8 patches -> 2 merged visual tokens
        px = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
        pos3d = np.array(
            [
                [[0, 1, 1, 2, 3]],
                [[0, 1, 1, 2, 3]],
                [[0, 1, 2, 3, 4]],
            ],
            dtype=np.int64,
        )
        routes = np.zeros((5, NUM_LAYERS, TOPK), dtype=np.uint16)
        hashes = _route_block_hashes(routes, (5,))
        specs = [
            ([1, IMG, IMG, 2, 4, 10], {3, 5}),
            ([1, IMG, IMG, 3, 4, 11], {3, 5}),
            ([1, IMG, IMG, 3, 4, 12], {2, 5}),
        ]
        states = []
        for uid, (tokens, sup_idx) in enumerate(specs):
            labels = [tokens[i] if i in sup_idx else IGNORE_IDX for i in range(len(tokens))]
            state = RolloutState(
                rollout_id=uid,
                group_id=0,
                message=[{"role": "user", "content": "prompt"}],
                prompt_ids=tokens[:3],
                response_ids=tokens[3:],
                response="resp",
                input_ids=list(tokens),
                labels=labels,
                logprobs=[0.0 if lbl == IGNORE_IDX else -0.1 for lbl in labels],
                reward={"score": 1.0},
                status=Status.COMPLETED,
                finish_reason="stop",
            )
            state.mm_info = {
                "pixel_values": px,
                "image_grid_thw": grid.copy(),
                "num_img_tokens": [8],
            }
            state.position_ids = pos3d.copy()
            state.routed_experts = _ROUTE_STORE.put(routes)
            state.route_block_hashes = hashes
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
            states.append(state)

        plan = TrainingController(workers=[object()])._build_pack_plan(
            states, 10, _worker_snapshot(), data_replicate_size=1
        )
        rank_plan = plan.ranks[0]
        local_states = [states[i] for i in rank_plan.global_indices]
        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": True,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": True,
            "tree_packing": True,
        }
        batch = TrainBatch(
            local_states,
            rank_plan,
            attrs,
            DistillationTrainerAdapter(None),
            pack_max_length=10,
            model_cfg=VLM_CFG,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1] * len(local_states))
        spec = PackSpec(need_visual=True, need_routed_experts=True, device="cpu")
        actual_tokens = 0
        for pack_indices in rank_plan.steps[0]:
            pack = batch.pack(pack_indices, spec)
            meta = pack.seq_ctx.tree_meta
            real_tokens = meta.num_real_tokens if meta is not None else sum(pack.lengths)
            assert real_tokens <= 10
            actual_tokens += real_tokens
        assert actual_tokens == int(plan.metrics["tree_packed_tokens"])

    def test_multimodal_dp_wave_balancing_and_shared_image_preservation(self):
        # 4 distinct image groups (4 sibling rollouts each); total tree tokens fit in one
        # pack_max_length=256, but dp_size=2 must spread them into 2 balanced packs (0 dummy packs)
        # while keeping 100% of within-group ViT dedup.
        sys_prompt = [100 + i for i in range(10)]
        grid = np.array([[1, 2, 4]], dtype=np.int64)  # 8 patches -> 2 merged img tokens
        states = []
        uid = 0
        for gid in range(4):
            px = torch.full((8, 3), float(gid + 1), dtype=torch.bfloat16)
            group_prefix = [1000 * (gid + 1) + i for i in range(10)]
            for leaf in range(4):
                # Include a post-image text token (200) before supervised response tokens so the
                # image span itself stays unsupervised and merges across all 4 sibling rollouts.
                prompt_toks = group_prefix + [IMG, IMG, 200]
                resp_toks = [500 + gid * 100 + leaf * 10 + i for i in range(6)]
                tokens = prompt_toks + resp_toks
                labels = [IGNORE_IDX] * len(prompt_toks) + resp_toks
                state = RolloutState(
                    rollout_id=uid,
                    group_id=gid,
                    message=[{"role": "user", "content": "prompt"}],
                    prompt_ids=prompt_toks,
                    response_ids=resp_toks,
                    response="resp",
                    input_ids=list(tokens),
                    labels=labels,
                    logprobs=[0.0 if lbl == IGNORE_IDX else -0.1 for lbl in labels],
                    reward={"score": 1.0},
                    status=Status.COMPLETED,
                    finish_reason="stop",
                )
                state.mm_info = {"pixel_values": px, "image_grid_thw": grid.copy(), "num_img_tokens": [8]}
                state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
                states.append(state)
                uid += 1

        # Exercises bfloat16 _hash_pixel_slice AND multimodal DP=2 wave balancing end-to-end.
        plan = TrainingController(workers=[object(), object()])._build_pack_plan(
            states, 256, _worker_snapshot(), data_replicate_size=1
        )
        assert plan.metrics["tree_pack_count"] == 2.0
        assert plan.metrics["packing/num_packs"] == 2.0
        assert plan.metrics["tree_linear_mm_patches"] == 16 * 8
        assert plan.metrics["tree_packed_mm_patches"] == 4 * 8  # full 4x ViT dedup preserved
        assert all(pack for rank in plan.ranks for step in rank.steps for pack in step)
        assert [len(rank.global_indices) for rank in plan.ranks] == [8, 8]

        # Even when distinct image groups share a text system prompt (like ZeroBench),
        # DP=2 wave balancing splits them once doing so lowers the dynamic padding bucket
        # (e.g. 1 pack of ~2500 -> bucket 3072 vs 2 packs of ~1300 -> bucket 2048).
        bucket_states = []
        buid = 0
        for gid in range(4):
            px = torch.full((8, 3), float(gid + 10), dtype=torch.bfloat16)
            body = [2000 * (gid + 1) + i for i in range(600)]
            for leaf in range(2):
                prompt_toks = sys_prompt + [IMG, IMG] + body
                resp_toks = [60000 + gid * 100 + leaf * 20 + i for i in range(10)]
                tokens = prompt_toks + resp_toks
                labels = [IGNORE_IDX] * len(prompt_toks) + resp_toks
                state = RolloutState(
                    rollout_id=buid,
                    group_id=gid,
                    message=[{"role": "user", "content": "prompt"}],
                    prompt_ids=prompt_toks,
                    response_ids=resp_toks,
                    response="resp",
                    input_ids=list(tokens),
                    labels=labels,
                    logprobs=[0.0 if lbl == IGNORE_IDX else -0.1 for lbl in labels],
                    reward={"score": 1.0},
                    status=Status.COMPLETED,
                    finish_reason="stop",
                )
                state.mm_info = {"pixel_values": px, "image_grid_thw": grid.copy(), "num_img_tokens": [8]}
                state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
                bucket_states.append(state)
                buid += 1
        bucket_plan = TrainingController(workers=[object(), object()])._build_pack_plan(
            bucket_states, 8192, _worker_snapshot(), data_replicate_size=1
        )
        assert bucket_plan.metrics["tree_pack_count"] == 2.0
        assert bucket_plan.metrics["tree_packed_mm_patches"] == 4 * 8

        # When two DIFFERENT groups share the exact same image, DP balancing must pre-merge them
        # rather than splitting the shared image across DP ranks and losing ViT dedup.
        shared_px = torch.full((8, 3), 7.0, dtype=torch.bfloat16)
        cross_states = []
        for idx, gid in enumerate((0, 0, 1, 1)):
            prompt_toks = sys_prompt + [IMG, IMG, 200]
            resp_toks = [900 + idx * 10 + i for i in range(4)]
            tokens = prompt_toks + resp_toks
            labels = [IGNORE_IDX] * len(prompt_toks) + resp_toks
            state = RolloutState(
                rollout_id=idx,
                group_id=gid,
                message=[{"role": "user", "content": "prompt"}],
                prompt_ids=prompt_toks,
                response_ids=resp_toks,
                response="resp",
                input_ids=list(tokens),
                labels=labels,
                logprobs=[0.0 if lbl == IGNORE_IDX else -0.1 for lbl in labels],
                reward={"score": 1.0},
                status=Status.COMPLETED,
                finish_reason="stop",
            )
            state.mm_info = {"pixel_values": shared_px, "image_grid_thw": grid.copy(), "num_img_tokens": [8]}
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
            cross_states.append(state)
        cross_plan = TrainingController(workers=[object(), object()])._build_pack_plan(
            cross_states, 256, _worker_snapshot(), data_replicate_size=1
        )
        assert cross_plan.metrics["tree_packed_mm_patches"] == 8.0

    def test_hash_pixel_slice_distinguishes_bf16_fp16_and_shape(self):
        # Codex P1 regression: BF16 1.0 and FP16 1.875 have identical raw bit pattern 0x3F80;
        # pixel-slice keys must encode dtype and slice shape so distinct images never collide.
        from xtuner.v1.rl.trainer.train_batch import _hash_pixel_slice, extract_image_spans_and_keys

        bf16_ones = torch.full((8, 3), 1.0, dtype=torch.bfloat16)
        fp16_1875 = torch.full((8, 3), 1.875, dtype=torch.float16)
        assert bf16_ones.view(torch.uint8).equal(fp16_1875.view(torch.uint8))
        assert _hash_pixel_slice(bf16_ones, 0, 8) != _hash_pixel_slice(fp16_1875, 0, 8)

        # Distinct slice shapes with identical byte content must hash differently too.
        assert _hash_pixel_slice(torch.zeros((8, 3), dtype=torch.float32), 0, 8) != _hash_pixel_slice(
            torch.zeros((4, 6), dtype=torch.float32), 0, 4
        )
        # Same dtype, shape, and values across torch.Tensor vs np.ndarray must keep identical keys.
        t_f32 = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        assert _hash_pixel_slice(t_f32, 0, 8) == _hash_pixel_slice(t_f32.numpy(), 0, 8)

        # End-to-end extract_image_spans_and_keys produces distinct image keys for BF16(1.0) vs FP16(1.875).
        grid = np.array([[1, 2, 4]], dtype=np.int64)
        ids = [10, IMG, IMG, 20]
        spans_bf16 = extract_image_spans_and_keys(
            ids, pixel_values=bf16_ones, image_grid_thw=grid, image_token_id=IMG, merge_unit=4
        )
        spans_fp16 = extract_image_spans_and_keys(
            ids, pixel_values=fp16_1875, image_grid_thw=grid, image_token_id=IMG, merge_unit=4
        )
        assert spans_bf16 is not None and spans_fp16 is not None
        assert spans_bf16[0][2] != spans_fp16[0][2]

    def test_mm_dp_wave_balancing_respects_hybrid_sort_linear_video_and_multistep(self):
        # Codex P1 regressions:
        # 1) Patch-primary hybrid_load_key order: 4 independent image units of lengths [100, 30, 90, 30]
        #    and patches [32, 32, 24, 8] on DP=2 cap=128 must keep per-wave max token sum 150 (not 190).
        # 2) Mixed image-tree + linear video: 2 images (len 40, 8 patches each) + 1 linear video
        #    (len 100, 16 patches) on DP=2 cap=128 must stay 1 wave (2 packs), not inflate to 2 waves,
        #    and under optimizer_steps=2 must keep 1 non-empty step (not inflate to 2 steps).
        from xtuner.v1.rl.trainer.pack import RLDataPacker, TreePackSample

        # Case 1a: singleton independent image samples (distinct image keys folded into match_input_ids)
        specs = [(100, 32), (30, 32), (90, 24), (30, 8)]
        samples = []
        lengths = []
        patches = []
        for idx, (tok_len, n_patch) in enumerate(specs):
            img_toks = n_patch // 4
            prefix = [1000 * (idx + 1) + i for i in range(tok_len - img_toks)]
            toks = tuple([IMG] * img_toks + prefix + [9000 + idx])
            match_toks = tuple([-10 - idx] * img_toks + prefix + [9000 + idx])
            lbls = tuple([IGNORE_IDX] * (len(toks) - 2) + list(toks[-2:]))
            samples.append(
                TreePackSample(
                    input_ids=toks,
                    labels=lbls,
                    group_id=idx,
                    match_input_ids=match_toks,
                    image_spans=((0, img_toks, n_patch),),
                    image_keys=((f"img_{idx}",),),
                )
            )
            lengths.append(tok_len)
            patches.append(n_patch)

        packer = RLDataPacker(128, 2, 1, 1, pack_strategy="tree")
        plan = packer.plan(lengths, mm_patch_counts=patches, tree_samples=samples)
        assert plan.metrics["packing/num_packs"] == 4.0
        wave_tok_sum = sum(
            max(
                packer._last_tree_tokens.get(tuple(rank.global_indices[i] for i in rank.steps[0][w]), 0)
                for rank in plan.ranks
            )
            for w in range(len(plan.ranks[0].steps[0]))
        )
        assert wave_tok_sum == 150

        # Case 1b: compressed 2-rollout tree units with the exact same effective lengths [100, 30, 90, 30]
        # and patches [32, 32, 24, 8] (no linear fallback) must ALSO keep per-wave max token sum 150.
        tree_samples_2 = []
        tree_lengths_2 = []
        tree_patches_2 = []
        for idx, (target_tree_len, n_patch) in enumerate(specs):
            img_toks = n_patch // 4
            # Edge len(prompt)-1 is supervised by tail[0], so each leaf forks there and adds 3 edges:
            # tree_tokens = (shared_len - 1) + 2 * 3 = shared_len + 5 = target_tree_len.
            shared_len = target_tree_len - 5
            prompt_tail = [2000 * (idx + 1) + i for i in range(shared_len - img_toks)]
            prompt = [IMG] * img_toks + prompt_tail
            match_prompt = [-100 - idx] * img_toks + prompt_tail
            for leaf in range(2):
                tail = [50000 + idx * 100 + leaf * 10 + j for j in range(2)]
                toks = tuple(prompt + tail + [9900 + idx * 10 + leaf])
                match_toks = tuple(match_prompt + tail + [9900 + idx * 10 + leaf])
                lbls = tuple([IGNORE_IDX] * len(prompt) + tail + [9900 + idx * 10 + leaf])
                tree_samples_2.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=idx,
                        match_input_ids=match_toks,
                        image_spans=((0, img_toks, n_patch),),
                        image_keys=((f"grp_img_{idx}",),),
                    )
                )
                tree_lengths_2.append(len(toks) - 1)
                tree_patches_2.append(n_patch)
        packer_tree = RLDataPacker(128, 2, 1, 1, pack_strategy="tree")
        plan_tree = packer_tree.plan(tree_lengths_2, mm_patch_counts=tree_patches_2, tree_samples=tree_samples_2)
        wave_tok_sum_tree = sum(
            max(
                packer_tree._last_tree_tokens.get(tuple(rank.global_indices[i] for i in rank.steps[0][w]), 0)
                for rank in plan_tree.ranks
            )
            for w in range(len(plan_tree.ranks[0].steps[0]))
        )
        assert wave_tok_sum_tree == 150

        # Case 2: 2 image samples (len 40, 8 patches each) + 1 linear video (len 100, 16 patches).
        mixed_samples = []
        mixed_lengths = []
        mixed_patches = []
        for idx in range(2):
            body = [3000 * (idx + 1) + i for i in range(39)]
            toks = tuple([IMG, IMG] + body)
            match_toks = tuple([-200 - idx, -200 - idx] + body)
            lbls = tuple([IGNORE_IDX] * 39 + list(toks[39:]))
            mixed_samples.append(
                TreePackSample(
                    input_ids=toks,
                    labels=lbls,
                    group_id=idx,
                    match_input_ids=match_toks,
                    image_spans=((0, 2, 8),),
                    image_keys=((f"mix_img_{idx}",),),
                )
            )
            mixed_lengths.append(40)
            mixed_patches.append(8)
        vid_toks = tuple([7000 + i for i in range(101)])
        mixed_samples.append(
            TreePackSample(
                input_ids=vid_toks,
                labels=tuple([IGNORE_IDX] * 99 + list(vid_toks[99:])),
                group_id=2,
                is_multimodal=True,
            )
        )
        mixed_lengths.append(100)
        mixed_patches.append(16)

        for opt_steps in (1, 2):
            p_mix = RLDataPacker(128, 2, 1, opt_steps, pack_strategy="tree")
            plan_mix = p_mix.plan(mixed_lengths, mm_patch_counts=mixed_patches, tree_samples=mixed_samples)
            assert plan_mix.metrics["packing/num_packs"] == 2.0
            assert plan_mix.metrics["packing/num_optimizer_steps"] == 1.0

        # Case 3 (Codex P1 regression): singleton fallback skips tree ViT dedup and encodes repeated
        # images twice. 5 independent groups (tree_len, patches_per_img, imgs_per_sample, leaves):
        # (55,8,2,1), (120,4,1,1), (35,32,1,2), (25,24,1,2), (90,24,1,2) where sample 0 repeats
        # the same image key twice. Splitting sample 0 into a singleton pack would raise effective
        # ViT patches from 92 to 100; packer must keep sample 0 merged in a tree pack (92 patches).
        fb_specs = [(55, 8, 2, 1), (120, 4, 1, 1), (35, 32, 1, 2), (25, 24, 1, 2), (90, 24, 1, 2)]
        fb_samples = []
        fb_lengths = []
        fb_patches = []
        for gid, (target_len, p_per_img, n_imgs, leaves) in enumerate(fb_specs):
            img_toks = p_per_img // 4
            spans = []
            keys = []
            prompt = []
            match_prompt = []
            pos = 0
            for img_i in range(n_imgs):
                spans.append((pos, pos + img_toks, p_per_img))
                keys.append((f"fb_img_{gid}",))  # sample 0 repeats the exact same image key twice
                prompt.extend([IMG] * img_toks)
                match_prompt.extend([-500 - gid] * img_toks)
                pos += img_toks
                prompt.append(4000 + gid * 10 + img_i)
                match_prompt.append(4000 + gid * 10 + img_i)
                pos += 1
            if leaves == 1:
                pad_text = [40000 + gid * 1000 + i for i in range(target_len - pos - 1)]
                toks = tuple(prompt + pad_text + [80000 + gid, 80001 + gid])
                match_toks = tuple(match_prompt + pad_text + [80000 + gid, 80001 + gid])
                lbls = tuple([IGNORE_IDX] * (len(toks) - 2) + list(toks[-2:]))
                fb_samples.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=gid,
                        match_input_ids=match_toks,
                        image_spans=tuple(spans),
                        image_keys=tuple(keys),
                    )
                )
                fb_lengths.append(len(toks) - 1)
                fb_patches.append(p_per_img * n_imgs)
            else:
                shared_extra = target_len - pos - 5
                pad_text = [40000 + gid * 1000 + i for i in range(shared_extra)]
                base_p = prompt + pad_text
                base_m = match_prompt + pad_text
                for leaf in range(leaves):
                    tail = [90000 + gid * 100 + leaf * 10 + j for j in range(2)]
                    toks = tuple(base_p + tail + [95000 + gid * 10 + leaf])
                    match_toks = tuple(base_m + tail + [95000 + gid * 10 + leaf])
                    lbls = tuple([IGNORE_IDX] * len(base_p) + tail + [95000 + gid * 10 + leaf])
                    fb_samples.append(
                        TreePackSample(
                            input_ids=toks,
                            labels=lbls,
                            group_id=gid,
                            match_input_ids=match_toks,
                            image_spans=tuple(spans),
                            image_keys=tuple(keys),
                        )
                    )
                    fb_lengths.append(len(toks) - 1)
                    fb_patches.append(p_per_img * n_imgs)

        p_fb = RLDataPacker(128, 2, 1, 1, pack_strategy="tree")
        plan_fb = p_fb.plan(fb_lengths, mm_patch_counts=fb_patches, tree_samples=fb_samples)
        # Sample 0 (repeated same image twice) must stay in a multi-sample tree pack, not split into (0,).
        sample0_packs = [
            tuple(rank.global_indices[i] for i in pack)
            for rank in plan_fb.ranks
            for step in rank.steps
            for pack in step
            if any(rank.global_indices[i] == 0 for i in pack)
        ]
        assert len(sample0_packs) == 1 and len(sample0_packs[0]) >= 2

    def test_mm_dp_wave_balancing_preserves_vit_peak_on_bucket_tie_and_prefilters_shared_img_merges(
        self, monkeypatch
    ):
        # Codex R3 P1 regressions:
        # 1) Equal-bucket tie must not worsen per-wave unique ViT patch peak: DP=2, cap=4096,
        #    align=512 with 3 distinct-image groups (2080,6400), (2112,3200), (1280,3200).
        #    Best-fit keeps wave max ViT=6400 (bucket 4096); balanced would spike ViT to 9600
        #    just to shave raw tokens 3392 -> 3360 in the same 4096 bucket.
        # 2) _merge_shared_image_units pre-filters by prefix capacity + bounded trials so 128
        #    unmergeable groups sharing a 1568-token image (3200 nodes each, cap=4096) perform
        #    zero expensive trie merge attempts instead of O(N^2) = 8128 trials.
        from xtuner.v1.rl.trainer import pack as pack_mod
        from xtuner.v1.rl.trainer.pack import RLDataPacker, TreePackSample

        # Case 1: equal-bucket tie ViT peak guard
        vit_specs = [(2080, 6400), (2112, 3200), (1280, 3200)]
        v_samples = []
        v_lengths = []
        v_patches = []
        for gid, (target_len, n_patch) in enumerate(vit_specs):
            img_toks = n_patch // 4
            shared_len = target_len - 5
            prompt_tail = [2000 * (gid + 1) + i for i in range(shared_len - img_toks)]
            prompt = [IMG] * img_toks + prompt_tail
            match_prompt = [-700 - gid] * img_toks + prompt_tail
            for leaf in range(2):
                tail = [70000 + gid * 100 + leaf * 10 + j for j in range(2)]
                toks = tuple(prompt + tail + [79000 + gid * 10 + leaf])
                match_toks = tuple(match_prompt + tail + [79000 + gid * 10 + leaf])
                lbls = tuple([IGNORE_IDX] * len(prompt) + tail + [79000 + gid * 10 + leaf])
                v_samples.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=gid,
                        match_input_ids=match_toks,
                        image_spans=((0, img_toks, n_patch),),
                        image_keys=((f"vit_img_{gid}",),),
                    )
                )
                v_lengths.append(len(toks) - 1)
                v_patches.append(n_patch)

        p_vit = RLDataPacker(4096, 2, 1, 1, pack_strategy="tree", tree_pad_align=512)
        plan_vit = p_vit.plan(v_lengths, mm_patch_counts=v_patches, tree_samples=v_samples)
        rank_vit_peaks = [
            p_vit._last_tree_patches.get(tuple(rank.global_indices[i] for i in rank.steps[0][0]), 0)
            for rank in plan_vit.ranks
        ]
        assert max(rank_vit_peaks) == 6400

        # Case 1b (Codex R4 P1 regression): multi-wave equal-bucket tie where sum of per-wave ViT peaks
        # ties (2816+2560 == 3840+1536 == 5376) but single-pack ViT peak spikes 2816 -> 3840 (+36%).
        # Packer must keep max single-pack ViT <= 2816.
        mw_specs = [(3040, 512), (1920, 2560), (2720, 1536), (3200, 2816), (1280, 1280)]
        mw_samples = []
        mw_lengths = []
        mw_patches = []
        for gid, (target_len, n_patch) in enumerate(mw_specs):
            img_toks = n_patch // 4
            shared_len = target_len - 5
            prompt_tail = [3000 * (gid + 1) + i for i in range(shared_len - img_toks)]
            prompt = [IMG] * img_toks + prompt_tail
            match_prompt = [-800 - gid] * img_toks + prompt_tail
            for leaf in range(2):
                tail = [80000 + gid * 100 + leaf * 10 + j for j in range(2)]
                toks = tuple(prompt + tail + [89000 + gid * 10 + leaf])
                match_toks = tuple(match_prompt + tail + [89000 + gid * 10 + leaf])
                lbls = tuple([IGNORE_IDX] * len(prompt) + tail + [89000 + gid * 10 + leaf])
                mw_samples.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=gid,
                        match_input_ids=match_toks,
                        image_spans=((0, img_toks, n_patch),),
                        image_keys=((f"mw_vit_img_{gid}",),),
                    )
                )
                mw_lengths.append(len(toks) - 1)
                mw_patches.append(n_patch)

        p_mw = RLDataPacker(4096, 2, 1, 1, pack_strategy="tree", tree_pad_align=512)
        plan_mw = p_mw.plan(mw_lengths, mm_patch_counts=mw_patches, tree_samples=mw_samples)
        all_pack_vit = [
            p_mw._last_tree_patches.get(tuple(rank.global_indices[i] for i in pack), 0)
            for rank in plan_mw.ranks
            for step in rank.steps
            for pack in step
            if pack
        ]
        assert max(all_pack_vit) == 2816

        # Case 1c (Codex R5 P1 regression): strict bucket reduction must still guard single-pack ViT peak.
        # DP=2, cap=8192, align=512, 3 distinct-image 2-leaf groups A(2800,4000), B(5600,2200), C(3200,2100)
        # where B & C share a 2600-token prefix (and A shares only 1). Best-fit packs A | BC (peak ViT 4300,
        # bucket 8192); balanced would repack B | CA (bucket 6144, but peak ViT spikes 4300 -> 6100 and
        # total tree nodes inflate 9000 -> 11599).
        bc_shared = [101] + [60000 + i for i in range(2599)]
        r5_groups = [
            # A: tree_len 2800, patches 4000 (1000 img toks), shares only token 101 with B/C
            (0, [101] + [IMG] * 1000 + [70000 + i for i in range(1794)], [101] + [-850] * 1000 + [70000 + i for i in range(1794)], (1, 1001, 4000), "r5_a"),
            # B: tree_len 5600, patches 2200 (550 img toks), shares bc_shared (2600) with C
            (1, bc_shared + [IMG] * 550 + [75000 + i for i in range(2445)], bc_shared + [-851] * 550 + [75000 + i for i in range(2445)], (2600, 3150, 2200), "r5_b"),
            # C: tree_len 3200, patches 2100 (525 img toks), shares bc_shared (2600) with B
            (2, bc_shared + [IMG] * 525 + [78000 + i for i in range(70)], bc_shared + [-852] * 525 + [78000 + i for i in range(70)], (2600, 3125, 2100), "r5_c"),
        ]
        r5_samples = []
        r5_lengths = []
        r5_patches = []
        for gid, prompt, match_prompt, span, img_key in r5_groups:
            for leaf in range(2):
                tail = [92000 + gid * 100 + leaf * 10 + j for j in range(2)]
                toks = tuple(prompt + tail + [96000 + gid * 10 + leaf])
                match_toks = tuple(match_prompt + tail + [96000 + gid * 10 + leaf])
                lbls = tuple([IGNORE_IDX] * len(prompt) + tail + [96000 + gid * 10 + leaf])
                r5_samples.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=gid,
                        match_input_ids=match_toks,
                        image_spans=(span,),
                        image_keys=((img_key,),),
                    )
                )
                r5_lengths.append(len(toks) - 1)
                r5_patches.append(span[2])

        p_r5 = RLDataPacker(8192, 2, 1, 1, pack_strategy="tree", tree_pad_align=512)
        plan_r5 = p_r5.plan(r5_lengths, mm_patch_counts=r5_patches, tree_samples=r5_samples)
        r5_pack_vit = [
            p_r5._last_tree_patches.get(tuple(rank.global_indices[i] for i in pack), 0)
            for rank in plan_r5.ranks
            for step in rank.steps
            for pack in step
            if pack
        ]
        assert max(r5_pack_vit) == 4300
        assert plan_r5.metrics["tree_packed_tokens"] == 9000.0

        # Case 2: 128 groups sharing a 1568-token image (3200 nodes each, cap=4096 -> merge needs 4832 > 4096)
        img_toks = 1568
        n_patch = img_toks * 4
        shared_img = [IMG] * img_toks
        shared_match = [-900] * img_toks
        big_samples = []
        big_lengths = []
        big_patches = []
        for gid in range(128):
            # 3200 nodes = (1568 + 1627 - 1) shared + 2 * 3 forked edges
            uniq_prompt = [10000 + gid * 2000 + i for i in range(1627)]
            prompt = shared_img + uniq_prompt
            match_prompt = shared_match + uniq_prompt
            for leaf in range(2):
                tail = [500000 + gid * 10 + leaf * 3 + j for j in range(2)]
                toks = tuple(prompt + tail + [900000 + gid * 10 + leaf])
                match_toks = tuple(match_prompt + tail + [900000 + gid * 10 + leaf])
                lbls = tuple([IGNORE_IDX] * len(prompt) + tail + [900000 + gid * 10 + leaf])
                big_samples.append(
                    TreePackSample(
                        input_ids=toks,
                        labels=lbls,
                        group_id=gid,
                        match_input_ids=match_toks,
                        image_spans=((0, img_toks, n_patch),),
                        image_keys=(("shared_big_img",),),
                    )
                )
                big_lengths.append(len(toks) - 1)
                big_patches.append(n_patch)

        premerge_calls = 0
        in_premerge = False
        orig_premerge = pack_mod._merge_shared_image_units
        orig_merge = pack_mod._merge_tree_unit

        def _wrap_premerge(*args, **kwargs):
            nonlocal in_premerge
            in_premerge = True
            try:
                return orig_premerge(*args, **kwargs)
            finally:
                in_premerge = False

        def _wrap_merge(*args, **kwargs):
            nonlocal premerge_calls
            if in_premerge:
                premerge_calls += 1
            return orig_merge(*args, **kwargs)

        monkeypatch.setattr(pack_mod, "_merge_shared_image_units", _wrap_premerge)
        monkeypatch.setattr(pack_mod, "_merge_tree_unit", _wrap_merge)

        p_big = RLDataPacker(4096, 2, 1, 1, pack_strategy="tree", tree_pad_align=128)
        plan_big = p_big.plan(big_lengths, mm_patch_counts=big_patches, tree_samples=big_samples)
        assert premerge_calls == 0
        assert plan_big.metrics["tree_pack_count"] == 128.0

    def test_snapshot_and_restore_nested_objectrefs_preserves_shared_identity(self, tmp_path, monkeypatch):
        import ray

        from xtuner.v1.rl.replay_buffer import (
            NaiveStorage,
            PandasStorage,
            StorageItem,
            _restore_nested_objectrefs,
            _snapshot_nested_objectrefs,
        )

        class _FakeRef:
            def __init__(self, hex_id: str):
                self._hex_id = hex_id

            def hex(self) -> str:
                return self._hex_id

        store: dict[str, Any] = {}
        put_calls: list[Any] = []
        get_calls: list[str] = []

        def fake_put(val):
            hex_id = f"ref_{len(put_calls):04d}"
            put_calls.append(val)
            store[hex_id] = val
            return _FakeRef(hex_id)

        def fake_get(ref):
            get_calls.append(ref.hex())
            return store[ref.hex()]

        monkeypatch.setattr(ray, "ObjectRef", _FakeRef)
        monkeypatch.setattr(ray, "put", fake_put)
        monkeypatch.setattr(ray, "get", fake_get)

        img_a = fake_put(torch.ones((4, 3), dtype=torch.bfloat16))
        img_b = fake_put(torch.zeros((4, 3), dtype=torch.bfloat16))
        put_calls.clear()

        batch = [
            [{"pixel_values": [img_a]}, {"pixel_values": [img_a]}],
            [{"pixel_values": [img_b]}, {"pixel_values": [img_b]}],
        ]
        snapped = _snapshot_nested_objectrefs(batch)
        assert len(get_calls) == 2
        assert snapped[0][0]["pixel_values"][0] is snapped[0][1]["pixel_values"][0]
        assert snapped[1][0]["pixel_values"][0] is snapped[1][1]["pixel_values"][0]

        save_path = tmp_path / "debug_rollout_1.pt"
        torch.save(snapped, save_path)
        reloaded = torch.load(save_path, map_location="cpu", weights_only=False)
        restored = _restore_nested_objectrefs(reloaded)
        assert len(put_calls) == 2
        assert restored[0][0]["pixel_values"][0].hex() == restored[0][1]["pixel_values"][0].hex()
        assert restored[1][0]["pixel_values"][0].hex() == restored[1][1]["pixel_values"][0].hex()
        assert restored[0][0]["pixel_values"][0].hex() != restored[1][0]["pixel_values"][0].hex()

        # Verify NaiveStorage and PandasStorage preserve shared ObjectRef across rows too.
        for backend in (NaiveStorage(), PandasStorage()):
            put_calls.clear()
            get_calls.clear()
            rs0 = RolloutState(
                rollout_id=0, group_id=0, message=[{"role": "user", "content": "p"}], mm_info={"pixel_values": [img_a]}
            )
            rs1 = RolloutState(
                rollout_id=1, group_id=0, message=[{"role": "user", "content": "p"}], mm_info={"pixel_values": [img_a]}
            )
            item0 = StorageItem(item=[rs0], uid=1, timestamp_id=1, task_name="t", status=Status.COMPLETED, staleness=0)
            item1 = StorageItem(item=[rs1], uid=2, timestamp_id=2, task_name="t", status=Status.COMPLETED, staleness=0)
            if isinstance(backend, NaiveStorage):
                backend._items = {1: item0, 2: item1}
            else:
                import pandas as pd

                backend._df = pd.DataFrame(
                    [
                        {"uid": 1, "timestamp_id": 1, "task_name": "t", "status": Status.COMPLETED, "staleness": 0, "item": [rs0]},
                        {"uid": 2, "timestamp_id": 2, "task_name": "t", "status": Status.COMPLETED, "staleness": 0, "item": [rs1]},
                    ]
                )
            sd = backend.state_dict()
            assert len(get_calls) == 1
            sd_path = tmp_path / f"{type(backend).__name__}.pt"
            torch.save(sd, sd_path)
            backend.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=False))
            assert len(put_calls) == 1
            if isinstance(backend, NaiveStorage):
                r0 = backend._items[1].item[0].mm_info["pixel_values"][0]
                r1 = backend._items[2].item[0].mm_info["pixel_values"][0]
            else:
                r0 = backend._df.iloc[0]["item"][0].mm_info["pixel_values"][0]
                r1 = backend._df.iloc[1]["item"][0].mm_info["pixel_values"][0]
            assert r0.hex() == r1.hex()


class TestSequenceContextVisualFeatureIndices:
    @staticmethod
    def _ctx(length: int, indices: list[int] | None) -> SequenceContext:
        ctx = SequenceContext.from_input_ids((torch.arange(length).view(1, -1),), device="cpu")
        if indices is not None:
            ctx.pixel_values = torch.zeros(8, 3)
            ctx.image_grid_thw = torch.tensor([[1, 2, 2]])
            ctx.visual_feature_indices = torch.tensor(indices, dtype=torch.long)
        return ctx

    def test_split_copy_and_to_preserve_visual_feature_indices(self, monkeypatch):
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: 1)
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 1
        ctx = self._ctx(6, [0, 2, 1, 2, 0, 1])
        shard = ctx.split(mesh)
        assert shard.visual_feature_indices is ctx.visual_feature_indices
        assert shard.copy().visual_feature_indices is ctx.visual_feature_indices
        assert shard.to("cpu").visual_feature_indices.tolist() == [0, 2, 1, 2, 0, 1]
        assert ctx.copy(visual_feature_indices=torch.tensor([3])).visual_feature_indices.tolist() == [3]

    def test_cat_offsets_visual_feature_indices_and_rejects_ambiguous_mix(self):
        a = self._ctx(3, [0, 2, 1])
        b = self._ctx(2, None)
        c = self._ctx(3, [0, 1, 1])
        packed = SequenceContext.cat([a, b, c])
        # a owns 3 unique feature rows, so c's local rows shift by 3.
        assert packed.visual_feature_indices.tolist() == [0, 2, 1, 3, 4, 4]
        assert packed.pixel_values.shape == (16, 3)

        ambiguous = self._ctx(2, None)
        ambiguous.pixel_values = torch.zeros(4, 3)
        with pytest.raises(ValueError, match="visual_feature_indices"):
            SequenceContext.cat([a, ambiguous])
