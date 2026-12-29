import torch

from xtuner.v1.ops_core.base import OptionalDep


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


def npu_flash_varlen_attn(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
):
    torch_npu = _NPU_EXT.require()
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    if not causal:
        fa_out = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            q.shape[1],
            pse=None,
            atten_mask=None,
            scale=scale,
            keep_prob=1 - dropout_p,
            input_layout="TND",
            actual_seq_qlen=tuple(cu_seqlens_q[1:].tolist()),
            actual_seq_kvlen=tuple(cu_seqlens_k[1:].tolist()),
        )[0]
    else:
        fa_out = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            q.shape[1],
            pse=None,
            atten_mask=torch.triu(torch.ones([2048, 2048], dtype=torch.bool, device=q.device), diagonal=1),
            scale=scale,
            keep_prob=1 - dropout_p,
            input_layout="TND",
            actual_seq_qlen=tuple(cu_seqlens_q[1:].tolist()),
            actual_seq_kvlen=tuple(cu_seqlens_k[1:].tolist()),
            sparse_mode=3,
        )[0]
    return fa_out
