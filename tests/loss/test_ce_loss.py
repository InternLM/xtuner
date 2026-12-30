"""Cross-entropy loss calibration and `build(..., like=seq_ctx)` CPU-first sharding.

Covered behavior:
- TestCELoss
    - test_global_loss_reduction: token 归一化的 eager/chunk 全局 loss 与梯度
    - test_other_loss_reduction: sample/square 归一化的全局权重
- TestCELossWithSP
    - test_sp_global_loss_reduction / test_sp_others_loss_reduction: SP=2 全局 loss 对齐
- TestCELossLikeBuild
    - test_like_supplies_packed_boundaries_and_device: like 提供 packed 边界与设备
    - test_legacy_signature_matches_like_build: 旧签名与 like 路径数值一致
- TestLossBuildLikeCPUFirst
    - test_base_rl_and_distillation_split_on_cpu_before_to: sp_split 先于 to(device)，只搬 1/sp_size 分片
    - test_resolve_build_target_rejects_conflicting_mesh: sp_mesh 与 like mesh 冲突报错
"""

import os
from functools import wraps
from unittest import TestCase

import parametrize
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.utils import pad_to_multiple_of, split_for_sequence_parallel
from xtuner.v1.loss.ce_loss import CELossConfig, CELossContext
from xtuner.v1.loss.utils import cal_global_grad_tokens, cal_global_sum_loss_weight, len2weight
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.utils.test_utils import assert_verbose_allclose, init_data_mesh


class TestCELoss(TestCase):
    def setUp(self) -> None:
        self.device = "cuda"  # liger loss must be tested on GPU
        self.dtype = torch.bfloat16
        self.input_dim = 2
        self.vocab_size = 4
        self.lm_head1 = nn.Linear(self.input_dim, self.vocab_size, bias=False).to(device=self.device, dtype=self.dtype)
        self.lm_head2 = nn.Linear(self.input_dim, self.vocab_size, bias=False).to(device=self.device, dtype=self.dtype)
        self.lm_head2.weight.data = self.lm_head1.weight.data.clone()

    @parametrize.parametrize(
        "loss_mode, grad_accumulation_steps, chunk_size, atol, rtol",
        [
            ("eager", 1, -1, 1e-4, 5e-2),
            ("chunk", 1, 1024, 1e-4, 5e-2),
            ("chunk", 1, 4096, 1e-4, 5e-2),
            ("chunk", 1, 14096, 1e-4, 5e-2),
            ("eager", 4, -1, 1e-4, 5e-2),
            ("chunk", 4, 1024, 1e-4, 5e-2),
        ],
    )
    def test_global_loss_reduction(self, loss_mode, grad_accumulation_steps, chunk_size, atol, rtol):
        B, S, D = 2, 4097, self.input_dim

        targets = []
        data_batch = []
        for _ in range(grad_accumulation_steps):
            target = torch.randint(0, D, (B * S,), device=self.device, dtype=torch.long)
            # Assign some random number of elements as ignore_index
            num_elements_to_assign = torch.randint(
                1, B * S // 2, (1,)
            ).item()  # Random number of elements to set to ignore_index
            indices_to_assign = torch.randperm(B * S)[:num_elements_to_assign]  # Randomly select indices
            target[indices_to_assign] = -100
            target = target.reshape(B, S)
            targets.append(target)

            # Note: input_ids/position_ids/cu_seq_lens_q/max_length_q 等都是假数据
            cu_seq_lens_q = torch.tensor([0, S, 2 * S], device=self.device, dtype=torch.int32)
            seq_ctx = SequenceContext(
                input_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
                position_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_q,
                max_length_q=1,
                max_length_k=1,
                device=self.device,
            )
            seq_ctx.to(self.device)
            data_batch.append({"seq_ctx": seq_ctx, "shifted_labels": target})

        global_grad_tokens = cal_global_grad_tokens(targets)

        loss_cfg = CELossConfig(mode=loss_mode, chunk_size=chunk_size, loss_reduction="token")
        seq_ctx_list: list[SequenceContext] = []
        loss_ctx_list: list[CELossContext] = []
        for data in data_batch:
            seq_ctx = data["seq_ctx"]
            seq_ctx_list.append(seq_ctx)
            loss_ctx = loss_cfg.build(data=data, sp_mesh=None)
            loss_ctx_list.append(loss_ctx)
        loss_ctx_list = CELossContext.build_batches(
            loss_ctx_list, cu_seq_lens_list=[seq_ctx.cu_seq_lens_q for seq_ctx in seq_ctx_list]
        )

        for i in range(grad_accumulation_steps):
            _tensor = torch.randn(B, S, D, device=self.device, dtype=self.dtype) * 2
            _input = _tensor.detach().clone().requires_grad_(True)
            _input2 = _tensor.detach().clone().requires_grad_(True)

            target = targets[i]

            # GT CE loss
            torch_ce = torch.nn.CrossEntropyLoss()
            logits = self.lm_head1(_input)
            loss1 = torch_ce(logits.float().view(-1, self.vocab_size), target.view(-1))
            loss1 = loss1 * (target >= 0).sum() / global_grad_tokens

            loss_ctx = loss_ctx_list[i]
            out = loss_ctx.forward(_input2, self.lm_head2.weight)
            loss2 = out[0]

            assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

            loss1.backward(gradient=torch.ones_like(loss1))
            loss2.backward(gradient=torch.ones_like(loss2))

            assert_verbose_allclose(_input.grad, _input2.grad, atol=atol, rtol=rtol)
            _input.grad.zero_()
            _input2.grad.zero_()

        assert_verbose_allclose(
            self.lm_head1.weight.grad,
            self.lm_head2.weight.grad,
            atol=atol,
            rtol=rtol,
        )
        self.lm_head2.weight.grad.zero_()
        self.lm_head1.weight.grad.zero_()

    @parametrize.parametrize(
        "loss_reduction, loss_mode, grad_accumulation_steps, chunk_size, atol, rtol",
        [
            ("square", "eager", 1, -1, 1e-4, 5e-2),
            ("square", "chunk", 1, 1024, 1e-4, 5e-2),
            ("square", "chunk", 1, 4096, 1e-4, 5e-2),
            ("square", "chunk", 1, 14096, 1e-4, 5e-2),
            ("square", "eager", 4, -1, 1e-4, 5e-2),
            ("square", "chunk", 4, 1024, 1e-4, 5e-2),
            ("sample", "eager", 1, -1, 1e-4, 5e-2),
            ("sample", "chunk", 1, 1024, 1e-4, 5e-2),
            ("sample", "chunk", 1, 4096, 1e-4, 5e-2),
            ("sample", "chunk", 1, 14096, 1e-4, 5e-2),
            ("sample", "eager", 4, -1, 1e-4, 5e-2),
            ("sample", "chunk", 4, 1024, 1e-4, 5e-2),
        ],
    )
    def test_other_loss_reduction(self, loss_reduction, loss_mode, grad_accumulation_steps, chunk_size, atol, rtol):
        B, S, D = 2, 4097, self.input_dim

        targets = []
        data_batch = []
        num_tokens_list = []
        for _ in range(grad_accumulation_steps):
            target = torch.randint(0, D, (B * S,), device=self.device, dtype=torch.long)
            # Assign some random number of elements as ignore_index
            num_elements_to_assign = torch.randint(
                1, B * S // 2, (1,)
            ).item()  # Random number of elements to set to ignore_index
            indices_to_assign = torch.randperm(B * S)[:num_elements_to_assign]  # Randomly select indices
            target[indices_to_assign] = -100
            target = target.reshape(1, -1)
            targets.append(target)

            # Note: input_ids/position_ids/cu_seq_lens_q/max_length_q 等都是假数据
            cu_seq_lens_q = torch.tensor([0, S, 2 * S], device=self.device, dtype=torch.int32)
            num_tokens = cu_seq_lens_q[1:] - cu_seq_lens_q[:-1]
            num_tokens_list.append(num_tokens)

            # Note: input_ids/position_ids/max_length_q 等都是假数据
            seq_ctx = SequenceContext(
                input_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
                position_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_q,
                max_length_q=1,
                max_length_k=1,
                device=self.device,
            )
            seq_ctx.to(self.device)
            data_batch.append({"seq_ctx": seq_ctx, "shifted_labels": target})

        global_grad_tokens, batch_loss_weights = cal_global_sum_loss_weight(targets, num_tokens_list, loss_reduction)
        for i in range(len(batch_loss_weights)):
            batch_loss_weights[i] = batch_loss_weights[i] / (global_grad_tokens + 1e-8)

        loss_cfg = CELossConfig(mode=loss_mode, chunk_size=chunk_size, loss_reduction=loss_reduction)
        seq_ctx_list: list[SequenceContext] = []
        loss_ctx_list: list[CELossContext] = []
        for data in data_batch:
            seq_ctx = data["seq_ctx"]
            seq_ctx_list.append(seq_ctx)
            loss_ctx = loss_cfg.build(data=data, sp_mesh=None)
            loss_ctx_list.append(loss_ctx)
        loss_ctx_list = CELossContext.build_batches(
            loss_ctx_list, cu_seq_lens_list=[seq_ctx.cu_seq_lens_q for seq_ctx in seq_ctx_list]
        )

        for i in range(grad_accumulation_steps):
            _tensor = torch.randn(B, S, D, device=self.device, dtype=self.dtype) * 2
            _input = _tensor.detach().clone().requires_grad_(True)
            _input2 = _tensor.detach().clone().requires_grad_(True)

            target = targets[i]
            _input_ = _input.reshape(1, -1, D)
            _input2_ = _input2.reshape(1, -1, D)

            # GT CE loss
            torch_ce = nn.CrossEntropyLoss(reduction="none")
            logits = self.lm_head1(_input_)
            loss1 = torch_ce(logits.float().view(-1, self.vocab_size), target.view(-1))
            loss1 = loss1 * batch_loss_weights[i]
            loss1 = loss1.sum()

            loss_ctx = loss_ctx_list[i]
            out = loss_ctx.forward(_input2_, self.lm_head2.weight)
            loss2 = out[0]

            assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

            loss1.backward(gradient=torch.ones_like(loss1))
            loss2.backward(gradient=torch.ones_like(loss2))

            assert_verbose_allclose(_input.grad, _input2.grad, atol=atol, rtol=rtol)
            _input.grad.zero_()
            _input2.grad.zero_()

        assert_verbose_allclose(
            self.lm_head1.weight.grad,
            self.lm_head2.weight.grad,
            atol=atol,
            rtol=rtol,
        )
        self.lm_head2.weight.grad.zero_()
        self.lm_head1.weight.grad.zero_()


def broadcast_weight(lm_head):
    rank = dist.get_rank()
    if rank == 0:
        master_weight = lm_head.weight.detach()
    else:
        master_weight = torch.empty_like(lm_head.weight)
    dist.broadcast(master_weight, src=0)
    with torch.no_grad():
        lm_head.weight.copy_(master_weight)


def prepare(fn):
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        self.device = "cuda"  # liger loss must be tested on GPU
        self.dtype = torch.bfloat16
        self.input_dim = 2
        self.vocab_size = 4
        self.create_pg(self.device)
        self.lm_head1 = nn.Linear(self.input_dim, self.vocab_size, bias=False).to(device=self.device, dtype=self.dtype)
        self.lm_head2 = nn.Linear(self.input_dim, self.vocab_size, bias=False).to(device=self.device, dtype=self.dtype)
        # 确保 world_size 张卡权重完全一致
        broadcast_weight(self.lm_head1)
        self.lm_head2.weight.data = self.lm_head1.weight.data.clone()

        fn(self, *args, **kwargs)

    return wrapper


class TestCELossWithSP(DistributedTestBase):
    def create_pg(self, device):
        ret = super().create_pg(device)
        os.environ["LOCAL_RANK"] = str(dist.get_rank())
        return ret

    @parametrize.parametrize(
        "loss_mode, sp_size, grad_accumulation_steps, chunk_size, atol, rtol",
        [
            ("eager", 1, 1, -1, 1e-4, 5e-2),
            ("eager", 2, 1, -1, 1e-4, 5e-2),
            ("chunk", 2, 1, 1024, 1e-4, 5e-2),
            ("chunk", 2, 1, 4096, 1e-4, 5e-2),
            ("chunk", 2, 1, 14096, 1e-4, 5e-2),
        ],
    )
    @prepare
    def test_sp_global_loss_reduction(self, loss_mode, sp_size, grad_accumulation_steps, chunk_size, atol, rtol):
        B, S, D = 2, 4097, self.input_dim
        target = torch.randint(0, D, (B * S,), device="cuda", dtype=torch.long)
        # Assign some random number of elements as ignore_index
        num_elements_to_assign = torch.randint(
            1, B * S // 2, (1,)
        ).item()  # Random number of elements to set to ignore_index
        indices_to_assign = torch.randperm(B * S)[:num_elements_to_assign]  # Randomly select indices
        target[indices_to_assign] = -100

        target = target.reshape(1, -1)
        # target[0, :4098] = -100

        dist.broadcast(target, src=0)

        _tensor = torch.randn(B, S, D, device=self.device, dtype=self.dtype) * 2
        dist.broadcast(_tensor, src=0)

        _input = _tensor.detach().clone().requires_grad_(True)
        _input2 = _tensor.detach().clone().requires_grad_(True)
        _input_ = _input.reshape(1, -1, D)
        _input2_ = _input2.reshape(1, -1, D)

        global_grad_tokens = (target >= 0).sum()

        torch_ce = torch.nn.CrossEntropyLoss()
        logits = self.lm_head1(_input_)
        loss1 = torch_ce(logits.float().view(-1, self.vocab_size), target.view(-1))
        loss1 = loss1 * (target >= 0).sum() / global_grad_tokens

        # Note: input_ids/position_ids/cu_seq_lens_q/max_length_q 等都是假数据
        cu_seq_lens_q = torch.tensor([0, S, 2 * S], device=self.device, dtype=torch.int32)
        seq_ctx = SequenceContext(
            input_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
            position_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_q,
            max_length_q=1,
            max_length_k=1,
            device=self.device,
        )
        seq_ctx.to(self.device)

        loss_cfg = CELossConfig(mode=loss_mode, chunk_size=chunk_size, loss_reduction="token")
        data_mesh = init_data_mesh(self.device, sp_size=sp_size)
        sp_mesh = data_mesh["sp"]
        seq_ctx.sequence_parallel_mesh = sp_mesh
        seq_ctx_list = [seq_ctx]
        loss_ctx = loss_cfg.build(data={"shifted_labels": target, "seq_ctx": seq_ctx}, sp_mesh=sp_mesh)
        loss_ctx_list = [loss_ctx]
        if sp_size > 1:
            seq_ctx_list[0] = seq_ctx_list[0].split(sequence_parallel_mesh=sp_mesh)
        loss_ctx_list = CELossContext.build_batches(loss_ctx_list, cu_seq_lens_list=[cu_seq_lens_q], sp_mesh=sp_mesh)

        multiple_of = sp_mesh.size()
        if sp_size > 1:
            pad_input = pad_to_multiple_of(_input2_, 0, multiple_of, 1)
            _input2_ = split_for_sequence_parallel(pad_input, dim=1, sp_mesh=sp_mesh)

        out = loss_ctx_list[0].forward(_input2_, self.lm_head2.weight)
        loss2 = out[0]
        assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

    @parametrize.parametrize(
        "loss_reduction, loss_mode, sp_size, grad_accumulation_steps, chunk_size, atol, rtol",
        [
            ("square", "eager", 1, 1, -1, 1e-4, 5e-2),
            ("square", "eager", 2, 1, -1, 1e-4, 5e-2),
            ("sample", "chunk", 1, 1, 1024, 1e-4, 5e-2),
            ("sample", "chunk", 2, 1, 4096, 1e-4, 5e-2),
            ("sample", "eager", 2, 1, -1, 1e-4, 5e-2),
            ("sample", "chunk", 2, 1, 1024, 1e-4, 5e-2),
            ("sample", "chunk", 2, 4, 4096, 1e-4, 5e-2),
        ],
    )
    @prepare
    def test_sp_others_loss_reduction(
        self, loss_reduction, loss_mode, sp_size, grad_accumulation_steps, chunk_size, atol, rtol
    ):
        B, S, D = 2, 4097, self.input_dim
        target = torch.randint(0, D, (B * S,), device="cuda", dtype=torch.long)
        # Assign some random number of elements as ignore_index
        num_elements_to_assign = torch.randint(
            1, B * S // 2, (1,)
        ).item()  # Random number of elements to set to ignore_index
        indices_to_assign = torch.randperm(B * S)[:num_elements_to_assign]  # Randomly select indices
        target[indices_to_assign] = -100

        target = target.reshape(1, -1)
        target[0, :4098] = -100

        dist.broadcast(target, src=0)

        _tensor = torch.randn(B, S, D, device=self.device, dtype=self.dtype) * 2
        dist.broadcast(_tensor, src=0)

        _input = _tensor.detach().clone().requires_grad_(True)
        _input2 = _tensor.detach().clone().requires_grad_(True)
        _input_ = _input.reshape(1, -1, D)
        _input2_ = _input2.reshape(1, -1, D)

        num_tokens = torch.tensor([S, S]).to(self.device, dtype=torch.int32)
        labels_list = torch.split(target, num_tokens.tolist(), dim=1)
        loss_weights_list = []
        for _labels in labels_list:
            num_effective_tokens = (_labels >= 0).sum().item()
            loss_weight = len2weight(num_effective_tokens, loss_reduction)
            loss_weight = torch.full(_labels.shape, loss_weight, device=_labels.device)
            loss_weight[_labels == -100] = 0.0
            loss_weights_list.append(loss_weight)
        loss_weights = torch.cat(loss_weights_list, dim=1)
        global_sum_loss_weight = loss_weights.sum()
        loss_weights = loss_weights / global_sum_loss_weight

        torch_ce = nn.CrossEntropyLoss(reduction="none")
        logits = self.lm_head1(_input_)
        loss1 = torch_ce(logits.float().view(-1, self.vocab_size), target.view(-1))
        loss1 = loss1 * loss_weights
        loss1 = loss1.sum()

        # Note: input_ids/position_ids/cu_seq_lens_q/max_length_q 等都是假数据
        cu_seq_lens_q = torch.tensor([0, S, 2 * S], device=self.device, dtype=torch.int32)
        seq_ctx = SequenceContext(
            input_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
            position_ids=torch.ones((1, 2), device=self.device, dtype=torch.long),
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_q,
            max_length_q=1,
            max_length_k=1,
            device=self.device,
        )
        seq_ctx.to(self.device)

        loss_cfg = CELossConfig(mode=loss_mode, chunk_size=chunk_size, loss_reduction=loss_reduction)
        data_mesh = init_data_mesh(self.device, sp_size=sp_size)
        sp_mesh = data_mesh["sp"]
        seq_ctx.sequence_parallel_mesh = sp_mesh
        seq_ctx_list = [seq_ctx]
        loss_ctx = loss_cfg.build(data={"shifted_labels": target, "seq_ctx": seq_ctx}, sp_mesh=sp_mesh)
        loss_ctx_list = [loss_ctx]
        if sp_size > 1:
            seq_ctx_list[0] = seq_ctx_list[0].split(sequence_parallel_mesh=sp_mesh)

        loss_ctx_list = CELossContext.build_batches(loss_ctx_list, cu_seq_lens_list=[cu_seq_lens_q], sp_mesh=sp_mesh)

        multiple_of = sp_mesh.size()
        if sp_size > 1:
            pad_input = pad_to_multiple_of(_input2_, 0, multiple_of, 1)
            _input2_ = split_for_sequence_parallel(pad_input, dim=1, sp_mesh=sp_mesh)
        loss2, _ = loss_ctx_list[0].forward(_input2_, self.lm_head2.weight)
        assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))


class TestCELossLikeBuild(TestCase):
    """``build(..., like=seq_ctx)`` 保持旧签名，并从 like 推导 packed 边界与输出设备。"""

    def test_like_supplies_packed_boundaries_and_device(self):
        # 行为：sample reduction 使用 like 的 packed 边界计算权重，输出留在 like 设备。
        labels = torch.tensor([[-100, 5, 6, -100]])
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")

        ctx = CELossConfig(loss_reduction="sample").build({"shifted_labels": labels}, like=seq_ctx)

        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.shifted_labels.device.type, "cpu")
        self.assertEqual(ctx.loss_kwargs.loss_weight.tolist(), [[0.0, 0.5, 0.5, 0.0]])

    def test_legacy_signature_matches_like_build(self):
        # 行为：旧签名 build(data, seq_ctx=..., device=...) 与 like= 路径数值一致。
        labels = torch.tensor([[-100, 5, 6, 7]])
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
        cfg = CELossConfig(loss_reduction="sample")

        by_like = cfg.build({"shifted_labels": labels}, like=seq_ctx)
        legacy = cfg.build({"shifted_labels": labels, "seq_ctx": seq_ctx}, device="cpu")

        assert by_like is not None and legacy is not None
        torch.testing.assert_close(by_like.loss_kwargs.loss_weight, legacy.loss_kwargs.loss_weight)

    def test_precomputed_loss_weight_with_like(self):
        # 行为：tree-packed SFT 传入预计算 loss_weight 时无需 cu_seq_lens_q 边界，且自动清零 ignore_idx 并拒绝 liger。
        labels = torch.tensor([[-100, 3, 4, -100]])
        weights = torch.tensor([[9.0, 2.0, 1.0, 5.0]])
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")

        ctx = CELossConfig(mode="eager", loss_reduction="sample").build(
            {"shifted_labels": labels, "loss_weight": weights},
            like=seq_ctx,
        )
        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.loss_weight.tolist(), [[0.0, 2.0, 1.0, 0.0]])

        with pytest.raises(ValueError, match="liger"):
            CELossConfig(mode="liger").build({"shifted_labels": labels, "loss_weight": weights}, like=seq_ctx)


class _FakeSPMesh:
    def size(self) -> int:
        return 2

    def get_local_rank(self) -> int:
        return 0


def _cpu_split(tensor: torch.Tensor, split_dim: int, padding_value) -> torch.Tensor:
    pad = (-tensor.shape[split_dim]) % 2
    if pad:
        shape = list(tensor.shape)
        shape[split_dim] = pad
        tensor = torch.cat([tensor, torch.full(shape, padding_value, dtype=tensor.dtype)], dim=split_dim)
    return tensor.narrow(split_dim, 0, tensor.shape[split_dim] // 2)


class TestLossBuildLikeCPUFirst(TestCase):
    """`build(..., like=...)` 必须在 CPU 完成 sp_split，再把 1/sp_size 分片搬到 device。"""

    def _instrument(self, modules, to_cls):
        events: list[tuple] = []
        originals = [(module, module.sp_split) for module in modules]
        original_to = to_cls.to

        def recording_split(tensor, sp_mesh, split_dim, padding_value):
            events.append(("sp_split", tensor.device.type, list(tensor.shape)))
            return _cpu_split(tensor, split_dim, padding_value)

        def recording_to(self, device):
            tensor_shapes = {key: list(value.shape) for key, value in self.__dict__.items() if torch.is_tensor(value)}
            events.append(("to", str(device), tensor_shapes))
            return original_to(self, device)

        for module, _ in originals:
            module.sp_split = recording_split
        to_cls.to = recording_to
        return events, originals, original_to

    @staticmethod
    def _restore(originals, to_cls, original_to):
        for module, original in originals:
            module.sp_split = original
        to_cls.to = original_to

    @staticmethod
    def _fake_split_ctx() -> SequenceContext:
        ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
        ctx.sequence_parallel_mesh = _FakeSPMesh()  # type: ignore[assignment]
        ctx._sp_rank = 0
        return ctx

    def test_base_rl_and_distillation_split_on_cpu_before_to(self):
        # 行为：GRPO/Distillation 的 sp_split 全部先于 to(device)，且 to 只看到 1/2 本地分片。
        import xtuner.v1.loss.ce_loss as ce_mod
        import xtuner.v1.rl.loss.base_loss as rl_mod
        import xtuner.v1.rl.loss.distillation_loss as distill_mod
        from xtuner.v1.rl.loss.base_loss import BaseRLLossKwargs

        ctx = self._fake_split_ctx()
        labels = torch.tensor([[-100, 5, 6, 7]])
        advantages = torch.ones(1, 4)
        rollout_logprobs = torch.full((1, 4), -0.3)
        modules = [ce_mod, rl_mod, distill_mod]

        events, originals, original_to = self._instrument(modules, BaseRLLossKwargs)
        try:
            grpo = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
                {"shifted_labels": labels, "advantages": advantages, "rollout_logprobs": rollout_logprobs},
                like=ctx,
            )
        finally:
            self._restore(originals, BaseRLLossKwargs, original_to)
        assert grpo is not None
        names = [event[0] for event in events]
        self.assertEqual(names[-1], "to")
        self.assertNotIn("sp_split", names[names.index("to") :])
        self.assertTrue(all(event[1] == "cpu" for event in events if event[0] == "sp_split"))
        to_shapes = events[-1][2]
        self.assertEqual(to_shapes["shifted_labels"], [1, 2])
        self.assertEqual(to_shapes["advantages"], [1, 2])
        self.assertEqual(to_shapes["rollout_logprobs"], [1, 2])

        events, originals, original_to = self._instrument(modules, BaseRLLossKwargs)
        try:
            distill = DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
                {
                    "shifted_labels": labels,
                    "advantages": advantages,
                    "rollout_logprobs": rollout_logprobs,
                    "teacher_logprobs": torch.full((1, 4), -0.2),
                },
                like=ctx,
            )
        finally:
            self._restore(originals, BaseRLLossKwargs, original_to)
        assert distill is not None
        names = [event[0] for event in events]
        self.assertEqual(names[-1], "to")
        self.assertNotIn("sp_split", names[names.index("to") :])
        self.assertTrue(all(event[1] == "cpu" for event in events if event[0] == "sp_split"))
        self.assertEqual(events[-1][2]["teacher_logprobs"], [1, 2])

    def test_resolve_build_target_rejects_conflicting_mesh(self):
        # 行为：sp_mesh 与 like 的 mesh 不是同一对象时直接报错，避免静默覆盖。
        ctx = self._fake_split_ctx()
        labels = torch.tensor([[-100, 5, 6, 7]])
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        data = {"shifted_labels": labels, "advantages": torch.ones(1, 4)}

        with pytest.raises(ValueError, match="Conflicting sp_mesh"):
            cfg.build(data, sp_mesh=_FakeSPMesh(), like=ctx, device="cpu")  # type: ignore[arg-type]
