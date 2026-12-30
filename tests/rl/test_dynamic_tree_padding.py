"""Coarse-bucket dynamic tree padding selection and safety gates."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.role_worker import RoleWorker
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch, select_tree_pack_length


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


class TestSelectTreePackLength:
    @pytest.mark.parametrize(
        ("num_real_tokens", "pack_max_length", "align", "expected"),
        [
            (0, 8192, 512, 2048),
            (2048, 8192, 512, 2048),
            (2049, 8192, 512, 3072),
            (5000, 8192, 512, 6144),
            (8192, 8192, 512, 8192),
            (9000, 10000, 1024, 9216),
            (500, 1024, 512, 1024),
            (200000, 262144, 1024, 262144),
            (140000, 200000, 1024, 196608),
        ],
    )
    def test_coarse_bucket_ladder_and_clamp(self, num_real_tokens, pack_max_length, align, expected):
        bucket = select_tree_pack_length(num_real_tokens, pack_max_length=pack_max_length, align=align)
        assert bucket == expected
        assert num_real_tokens <= bucket <= pack_max_length
        assert bucket % align == 0 or bucket == pack_max_length

    def test_alignment_sp_property(self):
        for sp_size in (1, 2, 4, 8):
            for pack_max_length in (8192, 16384, 131072):
                align = max(sp_size * 128, 512)
                for num_real_tokens in (1, 3000, 5000, 50000, 120000):
                    if num_real_tokens > pack_max_length:
                        continue
                    bucket = select_tree_pack_length(
                        num_real_tokens, pack_max_length=pack_max_length, align=align
                    )
                    assert bucket % sp_size == 0
                    assert num_real_tokens <= bucket <= pack_max_length

    @pytest.mark.parametrize(
        ("num_real_tokens", "pack_max_length", "align"),
        [(-1, 1024, 512), (1025, 1024, 512), (10, 0, 512), (10, 1024, 0)],
    )
    def test_invalid_inputs_raise(self, num_real_tokens, pack_max_length, align):
        with pytest.raises(ValueError):
            select_tree_pack_length(num_real_tokens, pack_max_length=pack_max_length, align=align)


def _make_states(with_r3: bool = False):
    prompt = list(range(3, 83))
    states = []
    store = _RouteStore()
    for index, response in enumerate((list(range(100, 110)), list(range(200, 210)))):
        tokens = prompt + response
        labels = [-100] * len(prompt) + response
        state = RolloutState(rollout_id=index, group_id=0, message=[], prompt_ids=prompt, response_ids=response)
        state.set_training_fields(input_ids=tokens, labels=labels, logprobs=[0.0] * len(tokens))
        if with_r3:
            raw = (np.arange((len(tokens) - 1) * 4, dtype=np.uint16).reshape(-1, 2, 2) % 8).astype(np.uint16)
            state.routed_experts = store.put(raw)
        states.append(state)
    return states, store


class TestTrainBatchDynamicTreePadding:
    def test_tree_pack_uses_coarse_bucket_and_empty_pack_shrinks(self):
        states, store = _make_states(with_r3=True)
        batch = TrainBatch(
            states,
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": True,
                "tree_packing": True,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8192,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, 0.2])
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=True,
            loss_keys=("advantages", "rollout_logprobs"),
            device="cpu",
            dynamic_tree_pad_align=1024,
        )
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", store.get):
            pack = batch.pack((0, 1), spec)
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None
        bucket = select_tree_pack_length(ctx.tree_meta.num_real_tokens, pack_max_length=8192, align=1024)
        assert bucket == 2048
        assert ctx.input_ids.shape == (1, bucket)
        assert ctx.tree_meta.num_tokens == bucket
        assert ctx.tree_meta.kpool_meta is not None and ctx.tree_meta.kpool_meta.tail_tokens.shape == (bucket, 3)
        assert ctx.rollout_routed_experts.shape == (bucket, 2, 2)
        assert ctx.rollout_routed_experts.dtype == torch.uint16
        for key in ("shifted_labels", "advantages", "rollout_logprobs"):
            assert pack.loss_fields[key].shape == (1, bucket)

        empty = batch.pack((), spec)
        assert empty.seq_ctx.input_ids.shape == (1, 1024)
        assert empty.seq_ctx.num_padding == 1024
        assert empty.loss_fields["shifted_labels"].shape == (1, 1024)

    def test_explicit_pad_to_overrides_dynamic_bucket(self):
        states, _ = _make_states(with_r3=False)
        batch = TrainBatch(
            states,
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": False,
                "tree_packing": True,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8192,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, 0.2])
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("advantages",),
            device="cpu",
            dynamic_tree_pad_align=1024,
        )
        pack = batch.pack((0, 1), spec, pad_to=4096)
        assert pack.seq_ctx.input_ids.shape == (1, 4096)
        assert pack.seq_ctx.tree_meta is not None and pack.seq_ctx.tree_meta.num_tokens == 4096


class _DummyRole(RoleWorker):
    role_name = "actor"

    def fit(self, batch):  # pragma: no cover
        raise NotImplementedError


class TestRoleWorkerDynamicPadGates:
    @staticmethod
    def _role(
        *,
        pack_strategy: str = "tree",
        pack_max_length: int = 131072,
        sp_size: int = 8,
        model_cfg=None,
    ) -> _DummyRole:
        role = _DummyRole.__new__(_DummyRole)
        role.config = SimpleNamespace(
            pack_strategy=pack_strategy,
            pack_max_length=pack_max_length,
            model_cfg=model_cfg or SimpleNamespace(compile_cfg=False),
            offload_rollout_routed_experts=False,
        )
        role.sp_mesh = SimpleNamespace(size=lambda: sp_size)
        role.device = torch.device("cpu")
        return role

    def test_enabled_only_for_safe_tree_configs(self):
        assert self._role()._dynamic_tree_pad_align() == 1024
        assert self._role(model_cfg=SimpleNamespace(compile_cfg=True))._dynamic_tree_pad_align() is None
        assert self._role(model_cfg=SimpleNamespace(compile_cfg=None))._dynamic_tree_pad_align() is None
        assert (
            self._role(
                model_cfg=SimpleNamespace(compile_cfg=False, float8_cfg=SimpleNamespace(enable_float8=True))
            )._dynamic_tree_pad_align()
            is None
        )
        assert (
            self._role(model_cfg=SimpleNamespace(compile_cfg=False, dispatcher="agrs"))._dynamic_tree_pad_align()
            is None
        )
        assert self._role(pack_strategy="legacy")._dynamic_tree_pad_align() is None

    def test_small_pack_fallback_alignment(self):
        assert self._role(pack_max_length=128, sp_size=4)._dynamic_tree_pad_align() == 4
        assert self._role(pack_max_length=256, sp_size=2)._dynamic_tree_pad_align() == 256
        assert self._role(pack_max_length=3072, sp_size=3)._dynamic_tree_pad_align() == 384

    def test_pack_spec_propagates_dynamic_align(self):
        role = self._role(
            pack_max_length=16384,
            sp_size=8,
            model_cfg=Qwen3Dense0P6BConfig(compile_cfg=False),
        )
        batch = SimpleNamespace(attrs={"use_3d_position_ids": False})
        spec = role._pack_spec(batch)
        assert isinstance(spec, PackSpec)
        assert spec.dynamic_tree_pad_align == 1024

        compiled = self._role(
            pack_max_length=16384,
            sp_size=8,
            model_cfg=Qwen3Dense0P6BConfig(compile_cfg=True),
        )
        assert compiled._pack_spec(batch).dynamic_tree_pad_align is None
