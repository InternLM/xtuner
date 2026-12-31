"""GRPO Trial 归约的核心 CPU 行为测试。"""

import math
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorSnapshot
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


POLICY = dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2)


def _config(**kwargs):
    return GRPOLossConfig(policy_loss_cfg=POLICY, loss_reduction="sample", **kwargs)


def _data(labels, counts):
    labels = torch.tensor([labels])
    return dict(
        shifted_labels=labels,
        advantages=torch.ones_like(labels).float(),
        old_logprobs=torch.zeros_like(labels).float(),
        trial_grad_tokens=torch.tensor([counts]),
    )


def _check_step(mode="eager", *, mesh=None, dp=None):
    # A 的三个 token 横跨两个 pack，B 只有一个。每个 pack 长度为奇数，SP 需要补齐。
    cfg = _config(mode=mode, chunk_size=2, use_kl_loss=True, kl_loss_type="k2", kl_loss_coef=0.4)
    packs = [_data([1, -100, 1], [3, 0, 3]), _data([1, 1, -100], [3, 1, 0])]
    contexts = []
    for i in [dp] if dp is not None else [0, 1]:
        ctx = cfg.build(packs[i], sp_mesh=mesh, device="cpu")
        labels = ctx.loss_kwargs.shifted_labels
        old = torch.full_like(labels, -math.log(2), dtype=torch.float32)
        is_weights = None
        if mesh is not None:
            labels = labels.clone()
            if dp == 0 and mesh.get_local_rank() == 0:
                labels[0, 0] = -100
            is_weights = torch.full_like(old, 1.5)
        # Teacher targets 已迁出 ActorSnapshot；这里只冻结 labels/old/IS/ref 四个字段。
        ctx.bind_actor_snapshot(ActorSnapshot(labels, old, is_weights, old - 0.3))
        contexts.append(ctx)

    head = torch.tensor([[-0.05], [0.05]], requires_grad=True)
    x = torch.tensor([[[1.0], [0.0], [1.0], [-1.0], [2.0], [0.0]]], requires_grad=True)
    if dp is not None:
        x = x.chunk(2, dim=1)[dp]
    if mesh is not None:
        x = torch.nn.functional.pad(x, (0, 0, 0, 1)).chunk(2, dim=1)[mesh.get_local_rank()]
    if mode == "chunk":
        contexts = [GRPOLossContext.cat(contexts)]
    GRPOLossContext.build_batches(contexts)
    loss = sum(ctx(row, head)[0] for ctx, row in zip(contexts, x.chunk(len(contexts), dim=1), strict=True))
    loss.backward()
    if dist.is_initialized():
        dist.all_reduce(head.grad)
        head.grad.div_(dist.get_world_size())

    ref_head = head.detach().requires_grad_()
    logits = torch.tensor([[1.0], [1.0], [-1.0], [2.0]]) @ ref_head.T
    log_ratio = logits.log_softmax(-1)[:, 1] + math.log(2)
    pg_scale = 1.5 if mesh is not None else 1.0
    per_token = -pg_scale * log_ratio.exp() + 0.2 * (log_ratio + 0.3).square()
    trial_a = per_token[1:3].sum() / 3 if mesh is not None else per_token[:3].mean()
    expected = (trial_a + per_token[3]) / 2
    expected.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(head.grad, ref_head.grad)


def _distributed(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=45))
    try:
        sp = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))["sp"]
        _check_step(mesh=sp, dp=rank // 2)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["eager", "chunk"])
def test_sample_loss_and_gradients(mode):
    # 分包累积与拼接分块都复现逐 Trial 解析公式与梯度。
    _check_step(mode)


def test_snapshot_mask_keeps_pre_is_denominator():
    # A 丢一个 token，B 全拒绝；两条 Trial 仍计入分母，KL 不乘 IS 倍率。
    cfg = _config(
        use_kl_loss=True,
        kl_loss_coef=0.4,
        rollout_is=RolloutImportanceSampling(
            rollout_is_mode="mask", rollout_is_threshold=(2.0, 0.5), rollout_is_mask_threshold=(2.0, 0.5)
        ),
    )
    data = _data([1, 1, 1], [2, 2, 1])
    data["rollout_logprobs"] = -torch.tensor([[1.5, 3.0, 3.0]]).log()
    staged = cfg.build(data, device="cpu")
    staged.compute_rollout_is(None, torch.tensor([2, 1]))
    k = staged.loss_kwargs
    ctx = cfg.build(data, device="cpu")
    ctx.bind_actor_snapshot(ActorSnapshot(k.shifted_labels, k.old_logprobs, k.is_weights, k.old_logprobs))
    GRPOLossContext.build_batches([ctx])
    torch.testing.assert_close(ctx.loss_kwargs.policy_loss_weight, torch.tensor([[0.375, 0.0, 0.0]]))
    torch.testing.assert_close(ctx.loss_kwargs.kl_loss_weight, torch.tensor([[0.1, 0.0, 0.0]]))


def test_distributed_dp_sp_parity(tmp_path):
    # 真实 Gloo 验证 DP2 × SP2 跨 rank 归一化与梯度一致。
    mp.spawn(_distributed, args=((tmp_path / "store").as_uri(),), nprocs=4)


def test_controller_trial_packing_and_step_boundary():
    # 控制器按 session/rollout 汇总 Trial 长度到 TrainBatch，拒绝跨 optimizer step 拆分。
    def _state(count, session=None, rollout=None):
        s = RolloutState(message=[], session_id=session, rollout_id=rollout, prompt_ids=[1], reward={"score": 1.0})
        s.set_training_fields(input_ids=[1] * 4, labels=[-100] * (4 - count) + [1] * count, logprobs=None)
        return s

    def _fit(groups, steps=1):
        workers = [MagicMock(), MagicMock()]
        workers[0].get_worker_cfg.remote.return_value = SimpleNamespace(
            optimizer_steps=steps,
            pack_strategy="lpt",
            pack_seed=None,
            pack_extra_buffer_size=0,
            pack_align=None,
            pack_order="plan",
            loss_cfg=GRPOLossConfig(policy_loss_cfg=POLICY, loss_reduction="sample"),
        )
        workers[0].get_data_replicate_size.remote.return_value = 1
        for w in workers:
            w.actor_fit.remote.return_value = {}
        with (
            patch("ray.get", side_effect=lambda v, timeout=None: v),
            patch("ray.put", side_effect=lambda v: v),
        ):
            TrainingController(workers).fit(groups, pack_max_length=7, rollout_idx=1)
        return [
            TrainBatch(
                w.load_train_batch.remote.call_args.args[0][0],
                w.load_train_batch.remote.call_args.args[1],
                w.load_train_batch.remote.call_args.args[2],
                DistillationTrainerAdapter(None),
                pack_max_length=7,
                model_cfg=SimpleNamespace(n_routed_experts=0),
                teacher_loss_keys=[],
                distillation_config=None,
            )
            for w in workers
        ]

    groups = [[_state(1, 0, 3), _state(2, 0, 4), _state(2, rollout=0), _state(2, rollout=0)]]
    batches = _fit(groups)
    assert batches[0].attrs["trial_supervised_tokens"] == [3, 3, 4, 4]
    pack = batches[0].pack(
        batches[0].plan.steps[0][0],
        PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu"),
    )
    assert pack.loss_fields["trial_grad_tokens"].dtype == torch.int32
    with pytest.raises(ValueError, match="same optimizer step"):
        _fit([[_state(1, 0) for _ in range(4)]], steps=2)
