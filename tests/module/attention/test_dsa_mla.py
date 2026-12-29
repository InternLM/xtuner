"""DSA MLA 的算子、attention、checkpoint 与序列并行行为测试。

TestTorchSparseMLA
    test_padded_indices_support_int32_and_backward: PyTorch 后端处理 padding、int32 和反向传播。
TestDSAAttention
    test_packed_inputs_respect_causal_boundaries_and_backward: packed attention 遵守分段因果边界并可反传。
    test_indexer_freeze_contract: indexer 默认冻结，未实现的可训练模式在 build 时拒绝。
    test_shared_layer_consumes_explicit_topk_ids: shared layer 复用显式 top-k IDs，漏传时立即报错。
    test_checkpoint_reuses_source_topk_storage: 显式 IDs 穿过 checkpoint，source indexer 不重算。
    test_absorbed_attention_matches_unabsorbed_mla: 吸收式 attention 与逐头上投影 K/V 的标准 MLA 输出和全部梯度一致。
    test_compiled_attention_matches_eager: 编译后 attention 的输出和梯度与 eager 一致。
TestAcceleratedSparseMLA
    test_tilelang_forward_backward_matches_torch: TileLang 前反向数值与 PyTorch 后端一致。
    test_cudnn_forward_backward_matches_torch: cuDNN DSA（FlashMLA 前向）在含 padding 的索引上前反向与 PyTorch 后端一致。
    test_compiled_cudnn_backward_matches_tilelang: 编译后的 cuDNN DSA 前反向与 TileLang 一致。
TestDSASequenceParallel
    test_packed_attention_matches_full_sequence: SP2 的输出、top-k 和输入梯度与完整序列一致。
    test_tilelang_indexer_matches_torch: SP2 query shard 的 TileLang indexer 与 PyTorch 一致。
    test_cudnn_local_query_global_kv_matches_full_sequence: SP2 cuDNN DSA 与完整序列数值一致。
"""

import math
import subprocess
import sys
from functools import cache

import pytest
import torch
import torch.distributed as dist

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.glm52 import DSAMLAConfig
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing
from xtuner.v1.module.attention.mla import mla_apply_rotary_pos_emb
from xtuner.v1.module_core.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module_core.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops.sparse_mla import dsa_topk_indices, sparse_mla
from xtuner.v1.utils.test_utils import init_data_mesh


BF16_ATOL = 1e-2
BF16_RTOL = 1.6e-2
DKV_ATOL = 1e-1
DKV_RTOL = 1e-1
CUDNN_DQ_ATOL = 5e-2
CUDNN_DQ_RTOL = 5e-2


@cache
def _tilelang_sparse_mla_available() -> bool:
    if not torch.cuda.is_available():
        return False
    result = subprocess.run(
        [sys.executable, "-c", "import tilelang"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return result.returncode == 0


@cache
def _cudnn_dsa_sparse_mla_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        return False
    # The backend runs the FlashMLA forward and the cuDNN DSA backward.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from flash_mla import flash_mla_sparse_fwd; "
            "from cudnn.deepseek_sparse_attention.sparse_attention_backward import sparse_attention_backward_wrapper",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _sparse_indices(seq_len: int, topk: int, device: str = "cuda") -> torch.Tensor:
    indices = torch.full((seq_len, 1, topk), -1, device=device, dtype=torch.int64)
    for token_idx in range(seq_len):
        valid = min(token_idx + 1, topk)
        indices[token_idx, 0, :valid] = torch.arange(token_idx + 1 - valid, token_idx + 1, device=device)
    return indices


def _tilelang_sparse_mla_inputs():
    torch.manual_seed(0)
    seq_len = 64
    q = torch.randn(seq_len, 16, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(seq_len, 1, 576, device="cuda", dtype=torch.bfloat16)
    return q, kv, _sparse_indices(seq_len, topk=64)


def _cudnn_dsa_sparse_mla_inputs():
    # FlashMLA's forward needs heads divisible by 64 and topk by 128.
    torch.manual_seed(0)
    seq_len = 128
    q = torch.randn(seq_len, 64, 576, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(seq_len, 1, 576, device="cuda", dtype=torch.bfloat16)
    return q, kv, _sparse_indices(seq_len, topk=128)


def _tiny_dsa_attention(
    indexer_types: list[str] | None = None,
    layer_idx: int = 0,
):
    return _tiny_dsa_config(indexer_types).build(hidden_size=4, layer_idx=layer_idx)


def _tiny_dsa_config(indexer_types: list[str] | None = None) -> DSAMLAConfig:
    return DSAMLAConfig(
        num_attention_heads=2,
        head_dim=2,
        kv_lora_rank=3,
        q_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=3,
        index_topk=4,
        index_head_dim=4,
        index_n_heads=2,
        indexer_types=indexer_types,
        sparse_mla_backend="torch",
        indexer_backend="torch",
    )


def _tiny_dsa_decoder(indexer_types: list[str], layer_idx: int) -> StandardDecoderLayer:
    return StandardDecoderLayer(
        layer_idx=layer_idx,
        attention=_tiny_dsa_config(indexer_types).build(hidden_size=4, layer_idx=layer_idx),
        mlp=DenseMLPConfig(hidden_size=4, intermediate_size=8, hidden_act="silu").build(),
        input_layernorm=RMSNorm(4, eps=1e-6),
        post_attention_layernorm=RMSNorm(4, eps=1e-6),
    )


def _explicit_topk_inputs(device: str, dtype: torch.dtype, seq_len: int = 6, topk: int = 4):
    hidden_states = torch.randn(1, seq_len, 4, device=device, dtype=dtype)
    position_embeddings = (
        torch.randn(1, seq_len, 2, device=device, dtype=dtype),
        torch.randn(1, seq_len, 2, device=device, dtype=dtype),
    )
    seq_ctx = SequenceContext.from_input_ids((torch.arange(1, seq_len + 1).view(1, -1),), device=device)
    return hidden_states, position_embeddings, seq_ctx, _sparse_indices(seq_len, topk, device).to(torch.int32)


def _unabsorbed_mla(attention, hidden_states, position_embeddings, topk_ids) -> torch.Tensor:
    """Standard MLA: up-project the latent to per-head K/V with kv_b_proj, then attend over the selected keys."""
    seq_len = hidden_states.shape[1]
    heads, nope, rope, value = (
        attention.num_attention_heads,
        attention.qk_nope_head_dim,
        attention.qk_rope_head_dim,
        attention.v_head_dim,
    )
    q = attention.q_b_proj(attention.q_a_layernorm(attention.q_a_proj(hidden_states)))
    q_nope, q_pe = q.view(1, seq_len, heads, nope + rope).transpose(1, 2).split([nope, rope], dim=-1)
    latent, k_pe = attention.kv_a_proj_with_mqa(hidden_states).split([attention.kv_lora_rank, rope], dim=-1)
    q_pe, k_pe = mla_apply_rotary_pos_emb(q_pe, k_pe.view(1, 1, seq_len, rope), *position_embeddings)
    kv = attention.kv_b_proj(attention.kv_a_layernorm(latent)).view(1, seq_len, heads, nope + value).transpose(1, 2)
    k_nope, v = kv.split([nope, value], dim=-1)
    scores = (q_nope @ k_nope.transpose(-1, -2) + q_pe @ k_pe.transpose(-1, -2)) * attention.softmax_scale
    selected = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device)
    for token_idx in range(seq_len):
        ids = topk_ids[token_idx, 0]
        selected[token_idx, ids[ids >= 0].long()] = True
    probs = scores.masked_fill(~selected, float("-inf")).softmax(dim=-1)
    return attention.o_proj((probs @ v).transpose(1, 2).reshape(1, seq_len, heads * value))


class TestTorchSparseMLA:
    def test_padded_indices_support_int32_and_backward(self):
        # 验证 PyTorch SparseMLA 忽略 -1 padding、接受 int32 索引并产生有限梯度。
        torch.manual_seed(0)
        q = torch.randn(4, 2, 6, requires_grad=True)
        kv = torch.randn(5, 1, 6, requires_grad=True)
        indices = torch.tensor(
            [
                [[0, -1, -1]],
                [[1, 0, -1]],
                [[2, 1, -1]],
                [[4, 3, 1]],
            ],
            dtype=torch.int64,
        )

        expected = sparse_mla(q.detach(), kv.detach(), indices, scaling=0.5, value_dim=4, backend="torch")
        actual = sparse_mla(q, kv, indices.to(torch.int32), scaling=0.5, value_dim=4, backend="torch")
        (actual.raw_output.square().mean() + actual.softmax_lse.mean()).backward()

        torch.testing.assert_close(actual.raw_output, expected.raw_output)
        torch.testing.assert_close(actual.softmax_lse, expected.softmax_lse)
        assert actual.raw_output.shape == (4, 2, 4)
        assert actual.softmax_lse.shape == (4, 2)
        assert torch.isfinite(q.grad).all()
        assert torch.isfinite(kv.grad).all()


class TestDSAAttention:
    def test_torch_indexer_matches_raw_gate_reference(self):
        # The torch backend owns the full Indexer scaling: callers pass raw
        # gates, and the causal top-k (including ``-1`` padding for invisible
        # slots) matches a reference that folds ``Ni**-0.5`` and ``Di**-0.5``
        # itself. Note top-k is positive-scale equivariant, so the assertion
        # holds for any positive scaling -- the raw-gate call contract and the
        # causal semantics are what this test pins down.
        torch.manual_seed(0)
        seq_len = 4
        index_n_heads = 3
        index_head_dim = 2
        q = torch.randn(1, seq_len, index_n_heads, index_head_dim)
        k = torch.randn(1, seq_len, index_head_dim)
        weights = torch.randn(1, seq_len, index_n_heads)
        seq_ctx = SequenceContext.from_input_ids(input_ids=(torch.arange(seq_len).view(1, -1),), device="cpu")

        actual = dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=2,
            backend="torch",
        )
        scores = torch.relu(torch.einsum("bshd,btd->bsht", q.float(), k.float()) * (index_head_dim**-0.5))
        index_scores = torch.einsum("bsht,bsh->bst", scores, weights * (index_n_heads**-0.5))
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        index_scores = index_scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        expected_scores, expected_indices = index_scores.topk(2, dim=-1)
        expected = expected_indices.masked_fill(expected_scores == -torch.inf, -1)

        torch.testing.assert_close(actual, expected.squeeze(0).unsqueeze(1).to(torch.int32))

    def test_indexer_backend_does_not_follow_sparse_mla_backend(self):
        # 选 SparseMLA 后端不应连带改变 indexer 后端：两者词表本就不同，隐式继承会让
        # 只属于 SparseMLA 的后端漏进 indexer。
        config = DSAMLAConfig(
            num_attention_heads=32,
            head_dim=128,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_topk=8,
            index_head_dim=128,
            index_n_heads=32,
            sparse_mla_backend="flash_mla_cudnn",
        )
        assert config.indexer_backend == "tilelang"
        assert DSAMLAConfig.model_fields["sparse_mla_backend"].default == "tilelang"

    def test_deep_gemm_fp8_indexer_backend_is_independent(self):
        config = DSAMLAConfig(
            num_attention_heads=32,
            head_dim=128,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_topk=8,
            index_head_dim=128,
            index_n_heads=32,
            sparse_mla_backend="torch",
            indexer_backend="deep_gemm_fp8",
        )
        attention = config.build(hidden_size=32)
        assert attention.sparse_mla_backend == "torch"
        assert attention.indexer_backend == "deep_gemm_fp8"
        assert attention.indexer.indexer_backend == "deep_gemm_fp8"

    def test_fp8_indexer_rejects_unsupported_head_count(self):
        # DeepGEMM's contiguous MQA only serves H in {32, 64, 128} at D=128;
        # fail fast in config validation instead of asserting inside the kernel.
        config = DSAMLAConfig(
            num_attention_heads=32,
            head_dim=128,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_topk=8,
            index_head_dim=128,
            index_n_heads=48,
            sparse_mla_backend="torch",
            indexer_backend="deep_gemm_fp8",
        )
        with pytest.raises(ValueError, match="head count"):
            config.build(hidden_size=32)

    def test_packed_inputs_respect_causal_boundaries_and_backward(self):
        # 验证 packed attention 不跨子序列取 key，并能对真实输入完成有限反向传播。
        torch.manual_seed(0)
        attention = _tiny_dsa_attention(indexer_types=["full"], layer_idx=0)
        hidden_states = torch.randn(1, 5, 4, requires_grad=True)
        seq_ctx = SequenceContext.from_input_ids(
            (torch.tensor([[1, 2]]), torch.tensor([[3, 4, 5]])),
            device="cpu",
        )
        position_embeddings = (torch.ones(1, 5, 2), torch.zeros(1, 5, 2))

        outputs = attention(hidden_states, position_embeddings, seq_ctx)
        outputs.projected_output.square().mean().backward()

        assert outputs.projected_output.shape == (1, 5, 4)
        assert outputs.raw_output.shape == (1, 5, 6)
        assert torch.isfinite(outputs.projected_output).all()
        assert torch.isfinite(hidden_states.grad).all()
        topk = outputs.layer_extra
        assert topk.dtype == torch.int32
        assert topk.is_contiguous()
        for token_idx, seq_start in [(0, 0), (1, 0), (2, 2), (3, 2), (4, 2)]:
            valid_indices = topk[token_idx, 0][topk[token_idx, 0] != -1]
            assert valid_indices.numel() == token_idx - seq_start + 1
            assert valid_indices.min().item() >= seq_start
            assert valid_indices.max().item() <= token_idx

    def test_indexer_freeze_contract(self):
        attention = _tiny_dsa_attention(indexer_types=["full"], layer_idx=0)

        assert all(not parameter.requires_grad for parameter in attention.indexer.parameters())

        config = _tiny_dsa_config(["full"])
        config.freeze_dsa_indexer = False
        with pytest.raises(ValueError, match="freeze_dsa_indexer=False"):
            config.build(hidden_size=4, layer_idx=0)

    def test_shared_layer_consumes_explicit_topk_ids(self):
        # 验证 shared attention 复用显式 IDs，并在漏传时立即报错。
        torch.manual_seed(0)
        source_attention = _tiny_dsa_attention(indexer_types=["full", "shared"], layer_idx=0)
        shared_attention = _tiny_dsa_attention(indexer_types=["full", "shared"], layer_idx=1)
        position_embeddings = (torch.ones(1, 4, 2), torch.zeros(1, 4, 2))
        hidden_states = torch.randn(1, 4, 4)
        seq_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu")

        source_outputs = source_attention(hidden_states, position_embeddings, seq_ctx)
        dsa_topk_ids = source_outputs.layer_extra
        shared_outputs = shared_attention(
            hidden_states,
            position_embeddings,
            seq_ctx,
            layer_ctx=dsa_topk_ids,
        )

        assert torch.isfinite(shared_outputs.projected_output).all()
        assert shared_outputs.layer_extra is dsa_topk_ids
        with pytest.raises(RuntimeError, match="requires dsa_topk_ids"):
            shared_attention(hidden_states, position_embeddings, seq_ctx)

    def test_checkpoint_reuses_source_topk_storage(self):
        # 验证显式 IDs 穿过 checkpoint 且真实 indexer backend 只执行一次。
        torch.manual_seed(0)
        source_block = apply_activation_checkpointing(_tiny_dsa_decoder(["full", "shared"], layer_idx=0))
        shared_block = apply_activation_checkpointing(_tiny_dsa_decoder(["full", "shared"], layer_idx=1))
        hidden_states = torch.randn(1, 4, 4, requires_grad=True)
        position_embeddings = (torch.ones(1, 4, 2), torch.zeros(1, 4, 2))
        seq_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu")
        indexer_calls = 0

        def count_indexer_call(*_args):
            nonlocal indexer_calls
            indexer_calls += 1

        hook = source_block.self_attn.indexer.register_forward_hook(count_indexer_call)

        try:
            source_outputs = source_block(
                hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )
            source_ids = source_outputs.layer_extra
            shared_outputs = shared_block(
                source_outputs.hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                layer_ctx=source_ids,
            )
            shared_ids = shared_outputs.layer_extra
            assert shared_ids.untyped_storage().data_ptr() == source_ids.untyped_storage().data_ptr()
            shared_outputs.hidden_states.square().mean().backward()
        finally:
            hook.remove()

        assert torch.isfinite(hidden_states.grad).all()
        assert source_ids.dtype == torch.int32
        assert indexer_calls == 1

    def test_absorbed_attention_matches_unabsorbed_mla(self):
        # 验证把 W_UK/W_UV 吸收进 query/输出的 DSA attention，与逐头上投影 K/V 的标准 MLA 在同一组 top-k 上
        # 的输出、输入梯度和全部参数梯度一致（float64，排除舍入）。
        torch.manual_seed(0)
        attention = _tiny_dsa_attention(indexer_types=["full"], layer_idx=0).double()
        hidden_states, position_embeddings, seq_ctx, topk_ids = _explicit_topk_inputs("cpu", torch.float64)
        params = [parameter for parameter in attention.parameters() if parameter.requires_grad]
        hidden_ref = hidden_states.clone().requires_grad_()
        hidden_states.requires_grad_()

        actual = attention(hidden_states, position_embeddings, seq_ctx, layer_ctx=topk_ids).projected_output
        expected = _unabsorbed_mla(attention, hidden_ref, position_embeddings, topk_ids)
        grad_output = torch.randn_like(expected)

        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual, [hidden_states, *params], grad_output)
        expected_grads = torch.autograd.grad(expected, [hidden_ref, *params], grad_output)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_compiled_attention_matches_eager(self):
        # 验证 torch.compile 下的 attention（与训练一样编译 forward）输出和全部梯度与 eager 一致。
        torch.manual_seed(0)
        attention = _tiny_dsa_attention(indexer_types=["full"], layer_idx=0).cuda()
        hidden_states, position_embeddings, seq_ctx, topk_ids = _explicit_topk_inputs("cuda", torch.float32)
        params = [parameter for parameter in attention.parameters() if parameter.requires_grad]
        hidden_eager = hidden_states.clone().requires_grad_()
        hidden_compiled = hidden_states.clone().requires_grad_()

        expected = attention(hidden_eager, position_embeddings, seq_ctx, layer_ctx=topk_ids).projected_output
        actual = torch.compile(attention)(hidden_compiled, position_embeddings, seq_ctx, layer_ctx=topk_ids)
        actual = actual.projected_output
        grad_output = torch.randn_like(expected)

        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        actual_grads = torch.autograd.grad(actual, [hidden_compiled, *params], grad_output)
        expected_grads = torch.autograd.grad(expected, [hidden_eager, *params], grad_output)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)


# The multiprocess cases must run before TileLang JIT is initialized in the
# pytest parent. With TileLang 0.1.11, spawning them afterwards crashes rank 0
# during child-process bootstrap, before the indexer kernel is invoked.
class TestDSASequenceParallel(DeterministicDDPTestCase):
    def test_packed_attention_matches_full_sequence(self):
        # 验证 SP2 packed attention 的输出、top-k 与输入梯度拼回后等同完整序列。
        self.create_pg("cuda")
        torch.manual_seed(7)
        attention = _tiny_dsa_attention().cuda()
        packed_input_ids = (
            torch.tensor([[1, 2, 3, 4, 5]], device="cuda"),
            torch.tensor([[6, 7, 8]], device="cuda"),
        )
        full_hidden_states = torch.randn(1, 8, 4, device="cuda", requires_grad=True)
        full_position_embeddings = (
            torch.randn(1, 8, 2, device="cuda"),
            torch.randn(1, 8, 2, device="cuda"),
        )
        full_output_grad = torch.randn(1, 8, 4, device="cuda")

        full_seq_ctx = SequenceContext.from_input_ids(packed_input_ids, device="cuda")
        expected_outputs = attention(
            full_hidden_states,
            position_embeddings=full_position_embeddings,
            seq_ctx=full_seq_ctx,
        )
        expected_output = expected_outputs.projected_output
        expected_topk = expected_outputs.layer_extra.clone()
        expected_output.backward(full_output_grad)
        expected_input_grad = full_hidden_states.grad.clone()
        attention.zero_grad(set_to_none=True)

        sp_mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        sp_seq_ctx = SequenceContext.from_input_ids(packed_input_ids, device="cuda").split(sp_mesh)
        shard_size = 4
        shard_start = sp_seq_ctx.sp_rank * shard_size
        shard_end = shard_start + shard_size
        local_hidden_states = full_hidden_states.detach()[:, shard_start:shard_end].clone().requires_grad_()
        local_outputs = attention(
            local_hidden_states,
            position_embeddings=tuple(x[:, shard_start:shard_end] for x in full_position_embeddings),
            seq_ctx=sp_seq_ctx,
        )
        local_output = local_outputs.projected_output
        local_topk = local_outputs.layer_extra
        local_output.backward(full_output_grad[:, shard_start:shard_end])

        gathered_output = [torch.empty_like(local_output) for _ in range(2)]
        gathered_topk = [torch.empty_like(local_topk) for _ in range(2)]
        gathered_input_grad = [torch.empty_like(local_hidden_states.grad) for _ in range(2)]
        sp_group = sp_mesh.get_group()
        dist.all_gather(gathered_output, local_output, group=sp_group)
        dist.all_gather(gathered_topk, local_topk, group=sp_group)
        dist.all_gather(gathered_input_grad, local_hidden_states.grad, group=sp_group)

        torch.testing.assert_close(torch.cat(gathered_output, dim=1), expected_output)
        torch.testing.assert_close(torch.cat(gathered_topk, dim=0), expected_topk)
        torch.testing.assert_close(torch.cat(gathered_input_grad, dim=1), expected_input_grad)

    @pytest.mark.skipif(not _tilelang_sparse_mla_available(), reason="requires CUDA and TileLang")
    def test_tilelang_indexer_matches_torch(self):
        # 验证 SP2 本地 query 配合全局 key 时，TileLang indexer 与 PyTorch oracle 一致。
        self.create_pg("cuda")
        torch.manual_seed(11)
        packed_input_ids = (
            torch.tensor([[1, 2, 3, 4, 5]], device="cuda"),
            torch.tensor([[6, 7, 8]], device="cuda"),
        )
        full_q = torch.randn(1, 8, 4, 128, device="cuda", dtype=torch.bfloat16)
        full_k = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16)
        full_weights = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32)
        sp_mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        seq_ctx = SequenceContext.from_input_ids(packed_input_ids, device="cuda").split(sp_mesh)
        shard_start = seq_ctx.sp_rank * 4
        shard_end = shard_start + 4

        expected = dsa_topk_indices(
            full_q[:, shard_start:shard_end],
            full_k,
            full_weights[:, shard_start:shard_end],
            seq_ctx,
            index_head_dim=128,
            index_topk=4,
            backend="torch",
        )
        actual = dsa_topk_indices(
            full_q[:, shard_start:shard_end],
            full_k,
            full_weights[:, shard_start:shard_end],
            seq_ctx,
            index_head_dim=128,
            index_topk=4,
            backend="tilelang",
        )

        torch.testing.assert_close(actual, expected)

    @pytest.mark.skipif(
        not (_tilelang_sparse_mla_available() and _cudnn_dsa_sparse_mla_available()),
        reason="requires CUDA, TileLang, and cuDNN DSA",
    )
    def test_cudnn_local_query_global_kv_matches_full_sequence(self):
        # 验证 SP2 cuDNN DSA 的本地 query 输出、dQ 及聚合 dKV 与完整序列 oracle 一致。
        self.create_pg("cuda")
        q, kv, indices = _cudnn_dsa_sparse_mla_inputs()
        full_q = q.detach().clone().requires_grad_()
        full_kv = kv.detach().clone().requires_grad_()
        expected = sparse_mla(full_q, full_kv, indices, scaling=0.2, backend="tilelang").raw_output
        output_grad = torch.randn_like(expected)
        expected.backward(output_grad)

        sp_mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        shard_size = q.shape[0] // 2
        shard_start = sp_mesh.get_local_rank() * shard_size
        shard_end = shard_start + shard_size
        local_q = q[shard_start:shard_end].detach().clone().requires_grad_()
        global_kv = kv.detach().clone().requires_grad_()
        actual = sparse_mla(
            local_q,
            global_kv,
            indices[shard_start:shard_end],
            scaling=0.2,
            backend="cudnn_dsa",
        ).raw_output
        actual.backward(output_grad[shard_start:shard_end])
        dist.all_reduce(global_kv.grad, group=sp_mesh.get_group())

        torch.testing.assert_close(actual, expected[shard_start:shard_end], atol=BF16_ATOL, rtol=BF16_RTOL)
        # cuDNN 的 dQ/dKV 逐元素偶有离群值（seq 128 时 236 万个 dQ 元素中 1 个差 0.058），按整体比较。
        for actual_grad, expected_grad in (
            (local_q.grad, full_q.grad[shard_start:shard_end]),
            (global_kv.grad, full_kv.grad),
        ):
            actual_grad, expected_grad = actual_grad.float().flatten(), expected_grad.float().flatten()
            relative_error = (actual_grad - expected_grad).norm() / expected_grad.norm().clamp_min(1e-12)
            cosine_similarity = torch.nn.functional.cosine_similarity(actual_grad, expected_grad, dim=0)
            self.assertLess(float(relative_error), 1e-2)
            self.assertGreater(float(cosine_similarity), 0.9999)

    @property
    def world_size(self) -> int:
        return 2


class TestAcceleratedSparseMLA:
    @pytest.mark.skipif(
        not _tilelang_sparse_mla_available(),
        reason="requires CUDA and importable TileLang runtime",
    )
    def test_tilelang_forward_backward_matches_torch(self):
        # 验证 TileLang SparseMLA 的输出、LSE、dQ 和 dKV 与 PyTorch oracle 一致。
        q, kv, indices = _tilelang_sparse_mla_inputs()
        scaling = 1 / math.sqrt(q.shape[-1])
        q_ref = q.detach().clone().requires_grad_()
        kv_ref = kv.detach().clone().requires_grad_()
        q_tilelang = q.detach().clone().requires_grad_()
        kv_tilelang = kv.detach().clone().requires_grad_()

        expected = sparse_mla(q_ref, kv_ref, indices, scaling=scaling, value_dim=512, backend="torch")
        actual = sparse_mla(
            q_tilelang,
            kv_tilelang,
            indices.to(torch.int32),
            scaling=scaling,
            value_dim=512,
            backend="tilelang",
        )
        grad_output = torch.randn_like(expected.raw_output)
        expected.raw_output.backward(grad_output)
        actual.raw_output.backward(grad_output)

        torch.testing.assert_close(actual.raw_output, expected.raw_output, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(actual.softmax_lse, expected.softmax_lse, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(q_tilelang.grad, q_ref.grad, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(kv_tilelang.grad, kv_ref.grad, atol=DKV_ATOL, rtol=DKV_RTOL)

    @pytest.mark.skipif(
        not _cudnn_dsa_sparse_mla_available(),
        reason="requires CUDA, FlashMLA, and cuDNN DSA sparse attention backward",
    )
    def test_cudnn_forward_backward_matches_torch(self):
        # 验证 cuDNN DSA 的输出、自然对数 LSE、dQ 和 dKV 与 PyTorch oracle 一致；前 127 个 token 的索引含 -1 padding。
        # oracle 用 float32：bf16 下 PyTorch 后端自身的 dKV 相对误差约 1.7%，大于被测后端的 0.26%。
        q, kv, indices = _cudnn_dsa_sparse_mla_inputs()
        scaling = 1 / math.sqrt(q.shape[-1])
        q_ref = q.detach().float().requires_grad_()
        kv_ref = kv.detach().float().requires_grad_()
        q_cudnn = q.detach().clone().requires_grad_()
        kv_cudnn = kv.detach().clone().requires_grad_()

        expected = sparse_mla(q_ref, kv_ref, indices, scaling=scaling, value_dim=512, backend="torch")
        actual = sparse_mla(
            q_cudnn,
            kv_cudnn,
            indices.to(torch.int32),
            scaling=scaling,
            value_dim=512,
            backend="cudnn_dsa",
        )
        grad_output = torch.randn_like(actual.raw_output)
        expected.raw_output.backward(grad_output.float())
        actual.raw_output.backward(grad_output)

        torch.testing.assert_close(actual.raw_output.float(), expected.raw_output, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(actual.softmax_lse, expected.softmax_lse, atol=BF16_ATOL, rtol=BF16_RTOL)
        for actual_grad, expected_grad in ((q_cudnn.grad, q_ref.grad), (kv_cudnn.grad, kv_ref.grad)):
            assert (actual_grad.float() - expected_grad).norm() / expected_grad.norm() < 1e-2

    @pytest.mark.skipif(
        not (_tilelang_sparse_mla_available() and _cudnn_dsa_sparse_mla_available()),
        reason="requires CUDA, TileLang, and cuDNN DSA sparse attention backward",
    )
    def test_compiled_cudnn_backward_matches_tilelang(self):
        # 验证 torch.compile 下 cuDNN DSA 的输出与梯度仍和 TileLang oracle 一致。
        q, kv, indices = _cudnn_dsa_sparse_mla_inputs()
        scaling = 1 / math.sqrt(q.shape[-1])

        def compiled_sparse_mla(q: torch.Tensor, kv: torch.Tensor, backend: str) -> torch.Tensor:
            return sparse_mla(
                q,
                kv,
                indices,
                scaling=scaling,
                value_dim=512,
                backend=backend,  # type: ignore[arg-type]
            ).raw_output

        compiled_sparse_mla = torch.compile(compiled_sparse_mla, fullgraph=False)
        q_tilelang = q.detach().clone().requires_grad_()
        kv_tilelang = kv.detach().clone().requires_grad_()
        q_cudnn = q.detach().clone().requires_grad_()
        kv_cudnn = kv.detach().clone().requires_grad_()

        expected = compiled_sparse_mla(q_tilelang, kv_tilelang, "tilelang")
        actual = compiled_sparse_mla(q_cudnn, kv_cudnn, "cudnn_dsa")
        grad_output = torch.randn_like(expected)
        expected.backward(grad_output)
        actual.backward(grad_output)

        torch.testing.assert_close(actual, expected, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(q_cudnn.grad, q_tilelang.grad, atol=CUDNN_DQ_ATOL, rtol=CUDNN_DQ_RTOL)
        torch.testing.assert_close(kv_cudnn.grad, kv_tilelang.grad, atol=DKV_ATOL, rtol=DKV_RTOL)
