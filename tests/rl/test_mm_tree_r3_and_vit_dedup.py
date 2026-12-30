"""Multimodal tree packing: atomic image-span R3 digests and ViT unique-image dedup."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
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
