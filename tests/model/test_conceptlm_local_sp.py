"""Distributed local merge/halo-expand equivalence against global gather/split."""

import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import _gather_sequence, _split_sequence
from xtuner.v1.module.concept_sequence import merge_chunks, expand_concepts
from xtuner.v1.module.concept_sequence_parallel import merge_local_chunks, expand_local_concepts


@pytest.mark.gpu
@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 8, reason="requires torchrun with eight ranks")
class TestLocalConceptSP:
    @classmethod
    def setup_class(cls) -> None:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        cls.mesh = init_device_mesh("cuda", (8,))

    @classmethod
    def teardown_class(cls) -> None:
        dist.destroy_process_group()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("lengths", [[256], [32, 64, 32, 128], [8, 12, 28, 76, 132]])
    @pytest.mark.parametrize("method", ["meanpooling", "first", "last"])
    @pytest.mark.parametrize("shift", [False, True])
    def test_local_merge_expand_forward_backward(
        self, dtype: torch.dtype, lengths: list[int], method: str, shift: bool,
    ) -> None:
        torch.manual_seed(617 + dist.get_rank())
        x = torch.randn(1, 32, 33, device="cuda", dtype=dtype, requires_grad=True)
        xc = x.detach().clone().requires_grad_()
        full, concept_lengths = merge_chunks(_gather_sequence(x, self.mesh), lengths, 4, method)
        ref = _split_sequence(full, self.mesh)
        got, got_lengths = merge_local_chunks(xc, lengths, 4, self.mesh, method)
        assert concept_lengths == got_lengths
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        ref_expanded = _split_sequence(expand_concepts(
            _gather_sequence(ref, self.mesh), lengths, concept_lengths, 4, shift
        ), self.mesh)
        got_expanded = expand_local_concepts(got, lengths, 4, self.mesh, shift)
        torch.testing.assert_close(got_expanded, ref_expanded, rtol=0, atol=0)
        grad = torch.randn_like(ref_expanded)
        ref_expanded.backward(grad)
        got_expanded.backward(grad)
        tol = dict(rtol=1e-6, atol=1e-6) if dtype == torch.float32 else dict(rtol=0.02, atol=0.02)
        torch.testing.assert_close(xc.grad, x.grad, **tol)
