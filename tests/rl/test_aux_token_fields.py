"""Optional per-token auxiliary fields through RL packing into loss kwargs.

Covered behavior:
- TestRolloutStateAuxFields
    - test_owned_copy_preserves_dtype_and_contiguity: 发布连续副本并保留 dtype，源数组修改不影响已发布字段
    - test_all_documented_dtypes: 支持 bool/uint8/int8..int64/float16..float64
    - test_atomic_publish_rejects_invalid: 非法名称/形状/长度/dtype 原子失败且保留旧字段
    - test_none_reset_and_discard_clear: None、reset_response 与 discard_rollout_state 清空字段
    - test_validate_training_rejects_tampered: 篡改长度或 dtype 被 validate_training / validate_train_group 拒绝
    - test_restore_replay_state_without_aux_fields: 旧 replay pickle 缺省为 None 并可正常校验
    - test_clone_for_attempt_preserves_fields_and_isolates_dict: clone_for_attempt 保留字段并隔离顶层 dict
- TestControllerAuxFields
    - test_prepare_derives_schema_and_omits_when_absent: 控制器推导批次 schema，无字段时省略 attr
    - test_prepare_rejects_mismatched_schema: 批内样本键/dtype 不一致立即报错并带 rollout_id
- TestTrainBatchAuxFields
    - test_pack_shifts_preserves_dtype_and_pads: 打包先丢首项、保留 dtype、按序拼接并零填充
    - test_padding_only_rank_uses_declared_schema: 空 rank 按声明 schema 物化全零 aux 字段并可构建 loss
    - test_batch_without_aux_fields_unchanged: 无 aux 字段的批次不改变 pack 字段集合
    - test_schema_mismatch_and_declared_schema: 样本 schema 不一致、声明不一致和不支持 dtype 立即报错
    - test_gating_and_actor_stage_keys: PackSpec 按 loss_keys 请求 aux，Actor 阶段自动带上该字段
    - test_name_collisions: 与 labels/advantages/rollout_logprobs 同名的 aux 字段互不覆盖
- TestLossAuxFields
    - test_build_passes_aux_into_kwargs: GRPO 与 Distillation 的 build 把 aux 字段写入 kwargs 且类型不变
    - test_build_like_seq_ctx_and_independent_contexts: 同一 pack 多次 build（含 like=）互不共享 dict
    - test_bind_actor_snapshot_keeps_aux: 绑定 ActorSnapshot 后 aux 字段保持不变
    - test_build_sp_split_preserves_dtypes: SP 切分保留 dtype，尾部补零且每个 rank 拿到本地分片
    - test_chunk_cat_and_to: chunk/cat/to 切分、合并、拒绝不一致 schema 并保持 dtype
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from xtuner.v1.data_proto.rl_data import (
    AUX_TOKEN_FIELD_DTYPE_NAMES,
    RolloutState,
    Status,
    discard_rollout_state,
    validate_train_group,
)
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import BaseRLLossKwargs, DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.rl.trainer.worker import TrainBatchAttr


class _FakeMesh:
    def __init__(self, size: int = 2) -> None:
        self._size = size

    def size(self) -> int:
        return self._size

    def get_group(self):
        return None


def _state(
    uid: int = 1,
    *,
    length: int = 5,
    with_logprobs: bool = True,
    **fields: list | np.ndarray,
) -> RolloutState:
    ids = list(range(uid * 10, uid * 10 + length))
    state = RolloutState(
        rollout_id=uid,
        group_id=uid,
        message=[],
        prompt_ids=ids[:2],
        response_ids=ids[2:],
        response="answer",
        reward={"score": 1.0},
        status=Status.COMPLETED,
    )
    state.response_model_steps = [1] * (length - 2)
    logprobs = [0.0, 0.0, *[-1.0] * (length - 2)] if with_logprobs else None
    state.set_training_fields(
        input_ids=ids,
        labels=[-100, -100, *ids[2:]],
        logprobs=logprobs,
        aux_token_fields=fields or None,
    )
    return state


def _attrs(states: list[RolloutState]) -> TrainBatchAttr:
    return TrainingController(workers=[])._prepare_rollout_items([states], rollout_idx=0)["batch_attr"]


def _batch(
    states: list[RolloutState],
    attrs: TrainBatchAttr | None = None,
    *,
    pack_max_length: int = 10,
    pack_loss_keys: list[str] | None = None,
) -> TrainBatch:
    indices = tuple(range(len(states)))
    if attrs is None:
        attrs = TrainBatchAttr(
            rollout_idx=0,
            use_3d_position_ids=False,
            pack_loss_keys=pack_loss_keys or [],
            has_routed_experts=False,
        )
    return TrainBatch(
        states,
        RankPlan(global_indices=indices, steps=((indices,),)),
        attrs,
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


class TestRolloutStateAuxFields(unittest.TestCase):
    """RolloutState 逐 token 辅助字段的发布、校验、清理与克隆契约。"""

    def test_owned_copy_preserves_dtype_and_contiguity(self):
        # 行为：发布时保存独立连续副本；调用方随后改写源数组不影响已发布值。
        source = np.arange(10, dtype=np.uint8)
        state = _state(age=source[::2], index=source[:5], flag=[True, False, True, False, True])
        source.fill(99)

        fields = state.aux_token_fields
        assert fields is not None
        self.assertTrue(fields["age"].flags.c_contiguous)
        np.testing.assert_array_equal(fields["age"], [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(fields["index"], [0, 1, 2, 3, 4])
        self.assertEqual(fields["flag"].dtype, np.dtype(np.bool_))

    def test_all_documented_dtypes(self):
        # 行为：文档列出的 numpy dtype 都可发布且类型保持不变。
        for name in AUX_TOKEN_FIELD_DTYPE_NAMES:
            with self.subTest(dtype=name):
                values = np.zeros(5, dtype=np.dtype(name)) if name == "bool" else np.arange(5, dtype=np.dtype(name))
                state = _state(field=values)
                assert state.aux_token_fields is not None
                self.assertEqual(state.aux_token_fields["field"].dtype, np.dtype(name))

    def test_atomic_publish_rejects_invalid(self):
        # 行为：任何非法 aux 输入都整体失败，不留下半更新且保留已发布字段。
        state = _state(age=np.arange(5))
        original = state.model_copy(deep=True)
        invalid_cases = [
            {"": np.zeros(5)},
            {7: np.zeros(5)},
            {"bad": np.zeros(6)},
            {"bad": np.zeros((1, 5))},
            *[{"bad": np.zeros(5, dtype=dtype)} for dtype in (np.uint16, np.complex64, "V1")],
        ]
        for invalid in invalid_cases:
            with self.subTest(invalid=invalid):
                with pytest.raises(ValueError, match="aux_token_fields"):
                    state.set_training_fields(
                        input_ids=[1, 2, 3, 4, 5],
                        labels=[-100, -100, 3, 4, 5],
                        logprobs=[0.0, 0.0, -1.0, -1.0, -1.0],
                        aux_token_fields={"ok": [1] * 5, **invalid},
                    )
                self.assertEqual(state.input_ids, original.input_ids)
                self.assertEqual(state.labels, original.labels)
                self.assertEqual(state.logprobs, original.logprobs)
                self.assertEqual(state.train_meta, original.train_meta)
                assert state.aux_token_fields is not None and set(state.aux_token_fields) == {"age"}
                np.testing.assert_array_equal(state.aux_token_fields["age"], np.arange(5))

    def test_none_reset_and_discard_clear(self):
        # 行为：显式传 None 清空字段；reset_response 与 discard_rollout_state 一并清空并保留训练元数据不变量。
        state = _state(age=np.arange(5))
        assert state.input_ids is not None and state.labels is not None
        state.set_training_fields(
            input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs, aux_token_fields=None
        )
        self.assertIsNone(state.aux_token_fields)

        state = _state(age=np.arange(5))
        state.reset_response()
        self.assertIsNone(state.aux_token_fields)
        self.assertIsNone(state.train_meta)

        state = _state(age=np.arange(5))
        discard_rollout_state(state)
        self.assertIsNone(state.aux_token_fields)

    def test_validate_training_rejects_tampered(self):
        # 行为：篡改长度或 dtype 的 aux 字段在 validate_training 与 validate_train_group 处失败。
        for tampered in (
            {"age": np.arange(3, dtype=np.uint8)},
            {"age": np.arange(5, dtype=np.uint16)},
        ):
            with self.subTest(tampered=tampered):
                state = _state(age=np.arange(5, dtype=np.uint8))
                validate_train_group([state], task_name="math")
                state.aux_token_fields = tampered
                with pytest.raises(ValueError, match="aux_token_fields"):
                    state.validate_training()
                with pytest.raises(ValueError, match="rollout_id=1.*aux_token_fields"):
                    validate_train_group([state], task_name="math")

    def test_restore_replay_state_without_aux_fields(self):
        # 行为：缺少 aux_token_fields 的历史 pickle 状态恢复后默认 None，并通过训练字段校验。
        saved = _state().__getstate__()
        saved["__dict__"].pop("aux_token_fields")
        restored = RolloutState.__new__(RolloutState)
        restored.__setstate__(saved)
        self.assertIsNone(restored.aux_token_fields)
        restored.validate_training()

    def test_clone_for_attempt_preserves_fields_and_isolates_dict(self):
        # 行为：clone_for_attempt 保留 aux 字段值，隔离顶层字段 dict，克隆体改写不回流源样本。
        source = _state(age=np.arange(5, dtype=np.uint8))
        clone = source.clone_for_attempt(group_id=7, rollout_id=8, session_id=9)
        assert clone.aux_token_fields is not None and source.aux_token_fields is not None
        self.assertEqual(clone.aux_token_fields, source.aux_token_fields)
        self.assertIsNot(clone.aux_token_fields, source.aux_token_fields)
        clone.aux_token_fields["age"] = np.zeros(5, dtype=np.uint8)
        np.testing.assert_array_equal(source.aux_token_fields["age"], np.arange(5, dtype=np.uint8))
        clone.validate_training()


class TestControllerAuxFields(unittest.TestCase):
    """TrainingController 从 rollout 样本推导批次级 aux schema 的契约。"""

    def test_prepare_derives_schema_and_omits_when_absent(self):
        # 行为：批次有 aux 时 attr 记录 name -> dtype；全部样本没有时省略该 attr。
        states = [
            _state(1, age=np.zeros(5, dtype=np.uint8), flag=np.zeros(5, dtype=np.bool_)),
            _state(2, age=np.zeros(5, dtype=np.uint8), flag=np.zeros(5, dtype=np.bool_)),
        ]
        attrs = _attrs(states)
        self.assertEqual(attrs["aux_token_field_dtypes"], {"age": "uint8", "flag": "bool"})
        self.assertNotIn("aux_token_field_dtypes", _attrs([_state()]))

    def test_prepare_rejects_mismatched_schema(self):
        # 行为：批内样本键集合或 dtype 不一致时在准备阶段立即报错并指明样本。
        mismatches = [
            ({}, {"age": np.zeros(5, dtype=np.uint8)}),
            ({"age": np.zeros(5, dtype=np.uint8)}, {"other": np.zeros(5, dtype=np.uint8)}),
            ({"age": np.zeros(5, dtype=np.uint8)}, {"age": np.zeros(5, dtype=np.int16)}),
        ]
        for first_fields, second_fields in mismatches:
            with self.subTest(first=first_fields.keys(), second=second_fields.keys()):
                with pytest.raises(ValueError, match="aux_token_fields.*rollout_id=2"):
                    _attrs([_state(1, **first_fields), _state(2, **second_fields)])


class TestTrainBatchAuxFields(unittest.TestCase):
    """TrainBatch 打包、零填充、padding-only rank 与 PackSpec 门控契约。"""

    def test_pack_shifts_preserves_dtype_and_pads(self):
        # 行为：打包先丢掉每条样本首项，保留 dtype，按 pack 顺序拼接并在 padding 位置补零。
        first = _state(1, age=np.array([9, 1, 2, 3, 4], np.uint8))
        second = _state(2, length=4, age=np.array([8, 5, 6, 7], np.uint8))
        batch = _batch([first, second], pack_loss_keys=["rollout_logprobs"])
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("advantages", "rollout_logprobs", "aux_token_fields"),
            device="cpu",
        )

        pack = batch.pack((1, 0), spec)
        self.assertEqual(
            pack.loss_fields["shifted_labels"].tolist(), [[-100, 22, 23, -100, 12, 13, 14, -100, -100, -100]]
        )
        age = pack.loss_fields["aux_token_fields"]
        self.assertIsInstance(age, dict)
        expected = torch.tensor([[5, 6, 7, 1, 2, 3, 4, 0, 0, 0]], dtype=torch.uint8)
        self.assertTrue(torch.equal(age["age"], expected))
        self.assertEqual(age["age"].dtype, torch.uint8)

        trimmed = batch.pack((0,), spec, pad_to=5)
        self.assertEqual(trimmed.loss_fields["aux_token_fields"]["age"].tolist(), [[1, 2, 3, 4, 0]])

    def test_padding_only_rank_uses_declared_schema(self):
        # 行为：没有本地样本的 rank 仍按控制器声明的 schema 物化全零 aux 字段，并可直接构建 loss。
        names = AUX_TOKEN_FIELD_DTYPE_NAMES
        donor = _state(1, **{name: np.ones(5, dtype=name) for name in names})
        attrs = _attrs([donor])
        batch = _batch([], attrs=attrs, pack_max_length=8)
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("advantages", "aux_token_fields"),
            device="cpu",
        )

        nullptr = batch.pack((), spec)
        aux = nullptr.loss_fields["aux_token_fields"]
        self.assertIsInstance(aux, dict)
        for name in names:
            dtype = getattr(torch, name)
            self.assertEqual(aux[name].dtype, dtype)
            self.assertEqual(tuple(aux[name].shape), (1, 8))
            torch.testing.assert_close(aux[name], torch.zeros((1, 8), dtype=dtype))

        for config in (GRPOLossConfig, DistillationLossConfig):
            ctx = config(policy_loss_cfg={"loss_type": "vanilla"}).build(nullptr.loss_fields, like=nullptr.seq_ctx)
            assert ctx is not None
            self.assertEqual(set(ctx.loss_kwargs.aux_token_fields), set(names))
            for name in names:
                self.assertEqual(ctx.loss_kwargs.aux_token_fields[name].dtype, getattr(torch, name))

        default_spec = PackSpec(need_visual=False, need_routed_experts=False, device="cpu")
        self.assertNotIn("aux_token_fields", batch.pack((), default_spec).loss_fields)

    def test_batch_without_aux_fields_unchanged(self):
        # 行为：批次没有 aux 时，默认 pack 不出现 aux 字段，显式请求得到 None，build 得到空 dict。
        states = [_state()]
        batch = _batch(states, _attrs(states), pack_loss_keys=["rollout_logprobs"])
        batch.set_advantages([1.0])
        data = batch.pack(
            (0,),
            PackSpec(
                need_visual=False,
                need_routed_experts=False,
                loss_keys=("advantages", "rollout_logprobs"),
                device="cpu",
            ),
        ).loss_fields
        self.assertNotIn("aux_token_fields", data)

        empty_pack = batch.pack((), PackSpec(need_visual=False, need_routed_experts=False, device="cpu"))
        self.assertNotIn("aux_token_fields", empty_pack.loss_fields)

        requested = batch.pack(
            (0,),
            PackSpec(
                need_visual=False,
                need_routed_experts=False,
                loss_keys=("advantages", "rollout_logprobs", "aux_token_fields"),
                device="cpu",
            ),
        )
        self.assertIsNone(requested.loss_fields["aux_token_fields"])

        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        first = cfg.build(data, device="cpu")
        second = cfg.build(data, device="cpu")
        assert first is not None and second is not None
        first.loss_kwargs.aux_token_fields["age"] = torch.zeros((1, 4))
        self.assertEqual(second.loss_kwargs.aux_token_fields, {})
        self.assertNotIn("aux_token_fields", data)

    def test_schema_mismatch_and_declared_schema(self):
        # 行为：样本 schema 不一致、声明 schema 不一致或不支持的 dtype 都在建批时立即报错。
        with pytest.raises(ValueError, match="rollout_id=2"):
            _attrs([_state(1, age=np.zeros(5, np.uint8)), _state(2, age=np.zeros(5, np.int16))])
        with pytest.raises(ValueError, match="rollout_id=2"):
            _batch([_state(1, age=np.zeros(5, np.uint8)), _state(2, age=np.zeros(5, np.int16))])

        state = _state(3, age=np.zeros(5, np.uint8))
        attrs = _attrs([state])
        attrs["aux_token_field_dtypes"] = {"age": "int16"}
        with pytest.raises(ValueError, match="rollout_id=3"):
            _batch([state], attrs)

        attrs = _attrs([state])
        attrs["aux_token_field_dtypes"] = {"age": "uint16"}
        with pytest.raises(ValueError, match="Unsupported dtype"):
            _batch([], attrs)

    def test_gating_and_actor_stage_keys(self):
        # 行为：PackSpec 只在请求 aux 时物化，默认不带；Actor 各阶段在批次有 schema 时自动请求。
        states = [_state(1, age=np.arange(5, dtype=np.uint8))]
        batch = _batch(states, pack_loss_keys=["rollout_logprobs"])

        default_pack = batch.pack((0,), PackSpec(need_visual=False, need_routed_experts=False, device="cpu"))
        self.assertNotIn("aux_token_fields", default_pack.loss_fields)

        requested = batch.pack(
            (0,),
            PackSpec(
                need_visual=False,
                need_routed_experts=False,
                loss_keys=("advantages", "aux_token_fields"),
                device="cpu",
            ),
            pad_to=4,
        )
        self.assertEqual(requested.loss_fields["aux_token_fields"]["age"].tolist(), [[1, 2, 3, 4]])

        all_fields = batch.pack(
            (0,),
            PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu"),
        )
        self.assertIn("aux_token_fields", all_fields.loss_fields)

        actor = ActorWorker
        keys = actor._stage_loss_keys(SimpleNamespace(), batch, include_teacher_keys=False)
        self.assertIn("aux_token_fields", keys)

        plain_batch = _batch([_state()], pack_loss_keys=["rollout_logprobs"])
        plain_keys = actor._stage_loss_keys(SimpleNamespace(), plain_batch, include_teacher_keys=False)
        self.assertNotIn("aux_token_fields", plain_keys)

    def test_name_collisions(self):
        # 行为：aux 字段名与标准 loss 字段同名时进入独立字典，不覆盖标准字段。
        names = ("labels", "shifted_labels", "advantages", "rollout_logprobs")
        state = _state(**{name: np.arange(5, dtype=np.int16) for name in names})
        self.assertEqual(state.labels, [-100, -100, 12, 13, 14])
        batch = _batch([state], pack_loss_keys=["rollout_logprobs"])
        batch.set_advantages([3.0])
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("advantages", "rollout_logprobs", "aux_token_fields"),
            device="cpu",
        )
        data = batch.pack((0,), spec, pad_to=4).loss_fields

        self.assertNotIn("labels", data)
        self.assertEqual(data["shifted_labels"].tolist(), [[-100, 12, 13, 14]])
        self.assertEqual(data["advantages"].tolist(), [[0.0, 3.0, 3.0, 3.0]])
        self.assertEqual(data["rollout_logprobs"].tolist(), [[0.0, -1.0, -1.0, -1.0]])
        for name in names:
            torch.testing.assert_close(data["aux_token_fields"][name], torch.tensor([[1, 2, 3, 4]], dtype=torch.int16))


class TestLossAuxFields(unittest.TestCase):
    """Loss build(like=)、SP 切分、chunk/cat 与快照绑定的 aux 字段契约。"""

    def test_build_passes_aux_into_kwargs(self):
        # 行为：GRPO 与 Distillation 的 build 都把 aux 字段写入 loss kwargs 并保留原 dtype。
        labels = torch.tensor([[-100, 2, 3, 4]])
        data = {
            "shifted_labels": labels,
            "advantages": torch.ones_like(labels, dtype=torch.float32),
            "aux_token_fields": {"age": torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)},
        }
        for config in (GRPOLossConfig, DistillationLossConfig):
            with self.subTest(config=config.__name__):
                ctx = config(policy_loss_cfg={"loss_type": "vanilla"}).build(data, device="cpu")
                assert ctx is not None
                self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].dtype, torch.uint8)
                self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].tolist(), [[1, 2, 3, 4]])

        ctx = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
            {"shifted_labels": labels, "advantages": torch.zeros_like(labels, dtype=torch.float32)},
            device="cpu",
        )
        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.aux_token_fields, {})

    def test_build_like_seq_ctx_and_independent_contexts(self):
        # 行为：like= 与直接 build 得到相同本地 aux 字段；每次 build 的字段 dict 相互独立。
        labels = torch.tensor([[-100, 2, 3, 4]])
        aux = {"age": torch.tensor([[0, 1, 2, 3]], dtype=torch.uint8)}
        data = {
            "shifted_labels": labels,
            "advantages": torch.zeros_like(labels, dtype=torch.float32),
            "aux_token_fields": aux,
        }
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})

        by_like = cfg.build(data, like=seq_ctx)
        legacy = cfg.build(data, device="cpu")
        assert by_like is not None and legacy is not None
        self.assertEqual(by_like.loss_kwargs.aux_token_fields["age"].device.type, "cpu")
        torch.testing.assert_close(
            by_like.loss_kwargs.aux_token_fields["age"], legacy.loss_kwargs.aux_token_fields["age"]
        )
        by_like.loss_kwargs.aux_token_fields["age"] = torch.zeros((1, 4), dtype=torch.uint8)
        self.assertEqual(legacy.loss_kwargs.aux_token_fields["age"].tolist(), [[0, 1, 2, 3]])
        self.assertIs(aux["age"], data["aux_token_fields"]["age"])

    def test_bind_actor_snapshot_keeps_aux(self):
        # 行为：绑定冻结 ActorSnapshot 替换 shifted_labels 后，aux 字段形状和 dtype 保持不变。
        labels = torch.tensor([[-100, 2, 3, 4]])
        expected = torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)
        ctx = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
            {
                "shifted_labels": labels,
                "advantages": torch.zeros_like(labels, dtype=torch.float32),
                "aux_token_fields": {"age": expected},
            },
            device="cpu",
        )
        assert ctx is not None
        snapshot_labels = torch.tensor([[-100, -100, 3, 4]])
        ctx.bind_actor_snapshot(
            SimpleNamespace(  # type: ignore[arg-type]
                shifted_labels=snapshot_labels,
                old_logprobs=torch.zeros_like(labels, dtype=torch.float32),
                is_weights=None,
                ref_logprobs=None,
            )
        )
        torch.testing.assert_close(ctx.loss_kwargs.shifted_labels, snapshot_labels)
        torch.testing.assert_close(ctx.loss_kwargs.aux_token_fields["age"], expected)

    def test_build_sp_split_preserves_dtypes(self):
        # 行为：SP>1 时 build 对 aux 字段按同类 padding 值切分，整数与 bool dtype 不丢失。
        labels = torch.tensor([[-100, 2, 3, 4, 5]])
        aux = {
            "age": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8),
            "flag": torch.tensor([[True, False, True, False, True]], dtype=torch.bool),
            "index": torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int64),
        }
        data = {
            "shifted_labels": labels,
            "advantages": torch.zeros_like(labels, dtype=torch.float32),
            "aux_token_fields": aux,
        }
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        for rank in (0, 1):
            with self.subTest(rank=rank):
                with patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=rank):
                    ctx = cfg.build(data, sp_mesh=_FakeMesh(), device="cpu")  # type: ignore[arg-type]
                assert ctx is not None
                for name, value in aux.items():
                    expected = torch.cat([value, value.new_zeros((1, 1))], dim=1).chunk(2, dim=1)[rank]
                    actual = ctx.loss_kwargs.aux_token_fields[name]
                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(actual.dtype, value.dtype)

    def test_chunk_cat_and_to(self):
        # 行为：chunk 按块切分 aux，cat 合并并拒绝 schema 不一致，to 搬运设备且保留 dtype。
        kwargs = BaseRLLossKwargs(
            shifted_labels=torch.tensor([[-100, 2, 3, 4, 5]]),
            advantages=torch.ones(1, 5),
            aux_token_fields={
                "age": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8),
                "flag": torch.tensor([[True, False, True, False, True]]),
                "index": torch.tensor([[10, 11, 12, 13, 14]]),
            },
        )

        chunks = kwargs.chunk(2)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(kwargs.aux_token_fields["age"].shape, (1, 5))
        for i, chunk in enumerate(chunks):
            for key, value in kwargs.aux_token_fields.items():
                torch.testing.assert_close(chunk.aux_token_fields[key], value[:, 2 * i : 2 * i + 2])

        merged = BaseRLLossKwargs.cat(chunks)
        for key, value in kwargs.aux_token_fields.items():
            torch.testing.assert_close(merged.aux_token_fields[key], value)
        moved = merged.to(torch.device("meta"))
        for key, value in kwargs.aux_token_fields.items():
            field = moved.aux_token_fields[key]
            self.assertEqual(field.device.type, "meta")
            self.assertEqual(field.dtype, value.dtype)
            self.assertEqual(field.shape, value.shape)

        for change in ("name", "dtype"):
            with self.subTest(change=change):
                bad_chunks = kwargs.chunk(2)
                fields = bad_chunks[-1].aux_token_fields
                if change == "name":
                    fields["turn"] = fields.pop("age")
                else:
                    fields["age"] = fields["age"].long()
                with pytest.raises(ValueError, match="aux_token_fields"):
                    BaseRLLossKwargs.cat(bad_chunks)


if __name__ == "__main__":
    unittest.main()
