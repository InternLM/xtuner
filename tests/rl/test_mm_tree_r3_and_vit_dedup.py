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
