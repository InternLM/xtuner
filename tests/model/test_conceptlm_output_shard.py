"""Run with torchrun --nproc-per-node=8 -m pytest on the target GPU node."""

import os
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.dense import conceptlm_ncp_dense_9b as model_module


@pytest.mark.gpu
@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 8, reason="requires torchrun with eight ranks")
class TestConceptLMOutputShard:
    @classmethod
    def setup_class(cls) -> None:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        cls.mesh = init_device_mesh("cuda", (8,))

    @classmethod
    def teardown_class(cls) -> None:
        dist.destroy_process_group()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "original,padded,hidden_length,output_length,fast",
        [
            ([128], [128], 16, 16, True),
            ([32, 64, 32], [32, 64, 32], 16, 16, True),
            ([31, 65, 32], [32, 68, 32], 20, 16, False),
            ([127], [127], 16, 16, False),
            ([128], [128], 16, 17, False),
        ],
    )
    def test_forward_backward_and_collective_elision(
        self, dtype: torch.dtype, original: list[int], padded: list[int],
        hidden_length: int, output_length: int, fast: bool,
    ) -> None:
        torch.manual_seed(193 + dist.get_rank())
        source = torch.randn(1, hidden_length, 17, device="cuda", dtype=dtype)
        context = cast(SequenceContext, SimpleNamespace(
            sequence_parallel_mesh=self.mesh,
            input_ids=torch.zeros(1, output_length, device="cuda", dtype=torch.long),
        ))
        upstream = torch.randn(1, output_length, 17, device="cuda", dtype=dtype)
        outputs, gradients = [], []
        for enabled in ("0", "1"):
            hidden = source.detach().clone().requires_grad_(True)
            with patch.dict(os.environ, {"NCP_DENSE_9B_LOCAL_OUTPUT_SHARD": enabled}):
                with patch.object(model_module, "_gather_sequence", wraps=model_module._gather_sequence) as gather:
                    output = model_module.ConceptLMNCPDense9B._restore_output_shard(hidden, context, original, padded)
                    assert gather.call_count == (0 if enabled == "1" and fast else 1)
                    if enabled == "1" and fast:
                        assert output is hidden
                    output.backward(upstream)
            outputs.append(output.detach())
            gradients.append(hidden.grad)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
