from __future__ import annotations

import torch
import torch.nn.functional as F

from .protocol import AttnOp, AttnOpOutputs, _doc_ids_from_cu_seqlens


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class TorchEagerAttnOp(AttnOp):
    """Pure-PyTorch HF-aligned attention oracle preserving BF16 matmul + FP32
    softmax bitwise."""

    name = "torch"

    def oracle_op(self) -> TorchEagerAttnOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int | torch.Tensor = 0,
        max_seqlen_k: int | torch.Tensor = 0,
        softmax_scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
        dropout_p: float = 0.0,
        causal: bool = True,
        deterministic: bool = False,
        s_aux: torch.Tensor | None = None,
        cu_seqlens_q_cpu: torch.Tensor | None = None,
    ) -> AttnOpOutputs:
        _ = (max_seqlen_q, max_seqlen_k, deterministic, cu_seqlens_q_cpu)
        bsz, num_q_heads, seq_q, _ = q.shape
        num_kv_heads = k.size(1)
        seq_k = k.size(2)
        if num_kv_heads != num_q_heads:
            k = repeat_kv(k, num_q_heads // num_kv_heads)
            v = repeat_kv(v, num_q_heads // num_kv_heads)

        scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
        # 保持 HF eager_attention_forward 精度路径：q.dtype 矩阵乘后仅对 softmax 做 FP32 上抛
        attn_weights = torch.matmul(q, k.transpose(2, 3)) * scale

        doc_q = _doc_ids_from_cu_seqlens(cu_seqlens_q.to(q.device), seq_q)
        doc_k = _doc_ids_from_cu_seqlens(cu_seqlens_k.to(q.device), seq_k)
        doc_mask = doc_q.unsqueeze(1) == doc_k.unsqueeze(0)
        pos_q = torch.arange(seq_q, device=q.device)
        pos_k = torch.arange(seq_k, device=q.device)
        rel_pos = pos_q.unsqueeze(1) - pos_k.unsqueeze(0)

        if window_size != (-1, -1):
            mask = doc_mask & (rel_pos >= 0) & (rel_pos < window_size[0])
        elif causal:
            mask = doc_mask & (rel_pos >= 0)
        else:
            mask = doc_mask

        attention_mask = torch.where(mask, 0.0, float("-inf")).to(attn_weights.dtype).view(1, 1, seq_q, seq_k)
        attn_weights = attn_weights + attention_mask

        if s_aux is not None:
            assert s_aux.numel() == num_q_heads, f"Expected s_aux length {num_q_heads}, got {s_aux.numel()}"
            sinks = s_aux.reshape(1, -1, 1, 1).expand(bsz, -1, seq_q, -1)
            combined_logits = torch.cat([attn_weights, sinks], dim=-1)
            combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
            probs = F.softmax(combined_logits, dim=-1, dtype=combined_logits.dtype)
            scores = probs[..., :-1]
            attn_logits = combined_logits.detach()
        else:
            scores = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(attn_weights.dtype)
            attn_logits = attn_weights.detach()

        scores = F.dropout(scores, p=dropout_p, training=True)
        raw_output = torch.matmul(scores.to(v.dtype), v).transpose(1, 2).contiguous()
        return {
            "raw_output": raw_output,
            "softmax_lse": None,
            "attn_logits": attn_logits,
        }


TORCH_EAGER_ATTN = TorchEagerAttnOp()
