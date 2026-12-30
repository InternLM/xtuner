from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from pydantic import Field
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.rl.utils.misc import gather_logprobs
from xtuner.v1.utils.device import get_device

from .base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from .utils import sp_split


if TYPE_CHECKING:
    from xtuner.v1.data_proto.sequence_context import SequenceContext


DEVICE = get_device()


class LogProbConfig(BaseLossConfig):
    @property
    def loss_ctx_cls(self) -> type["LogProbContext"]:
        return LogProbContext

    @property
    def _loss_kwargs_cls(self) -> type["LogProbKwargs"]:
        return LogProbKwargs

    def build(
        self,
        data: dict,
        sp_mesh: DeviceMesh | None = None,
        device: str | torch.device | None = None,
        *,
        like: "SequenceContext | None" = None,
    ) -> "LogProbContext | None":
        """Build a log-prob context from full labels.

        Args:
            data (dict): Data dict containing full ``shifted_labels``.
            sp_mesh (DeviceMesh | None): Sequence parallel mesh.
            device (str | torch.device): Device of the returned labels.
            like (SequenceContext | None): Already split pack context; supplies the
                mesh and device.

        Returns:
            LogProbContext | None: The local context, or None without labels.
        """
        if "shifted_labels" not in data:
            return None
        sp_mesh, device = self._resolve_build_target(sp_mesh, device, like, DEVICE)
        loss_kwargs = LogProbKwargs(shifted_labels=data["shifted_labels"])
        if sp_mesh is not None and sp_mesh.size() > 1:
            loss_kwargs = loss_kwargs.sp_split(sp_mesh)
        loss_kwargs.shifted_labels = loss_kwargs.shifted_labels.to(device)
        return self.loss_ctx_cls(self, loss_kwargs)


class LogProbKwargs(BaseLossKwargs):
    shifted_labels: torch.Tensor

    def sp_split(self, sp_mesh: DeviceMesh) -> "LogProbKwargs":
        self.shifted_labels = sp_split(self.shifted_labels, sp_mesh=sp_mesh, split_dim=1, padding_value=-100)
        return self


class LogProbContext(BaseLossContext):
    loss_cfg: LogProbConfig
    loss_kwargs: LogProbKwargs

    @staticmethod
    def build_batches(  # type: ignore[override]
        loss_ctx_list: list["LogProbContext"], *args: Any, **kwargs: Any
    ) -> list["LogProbContext"]:
        del args, kwargs
        batch_size = len(loss_ctx_list)
        for loss_ctx in loss_ctx_list:
            loss_ctx._batch_size = batch_size
        return loss_ctx_list

    def loss_fn(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: LogProbKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        logits = F.linear(hidden_states, head_weight, head_bias).float()
        logprobs = gather_logprobs(logits, loss_kwargs.shifted_labels)
        return logprobs, (None, {})

    def chunk_mode(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: LogProbKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        assert self.loss_cfg.chunk_size is not None, "chunk_size must be set in chunk mode"

        bs, seq_len = loss_kwargs.shifted_labels.shape
        labels = loss_kwargs.shifted_labels
        logprobs = torch.zeros((bs, seq_len), device=labels.device)
        flat_labels = labels.reshape(-1)
        # This context is forward-only: prompt/padding positions (label == ignore_idx) need no
        # LM-head GEMM at all. Compacting them out gives 0 FLOPs on pure-prompt SP shards and
        # skips ~80% of the FP32 lm_head compute on long RL trajectories; supervised positions
        # keep the exact same log-prob values copied back in place.
        valid_idx = torch.nonzero(flat_labels.ne(self.loss_cfg.ignore_idx), as_tuple=True)[0]
        if valid_idx.numel() == 0:
            return logprobs, (None, {})
        flat_hidden = hidden_states.reshape(bs * seq_len, hidden_states.shape[-1])
        flat_out = logprobs.view(-1)
        chunk_size = self.loss_cfg.chunk_size
        for i in range(0, valid_idx.numel(), chunk_size):
            idx = valid_idx[i : i + chunk_size]
            hidden_states_chunk = flat_hidden.index_select(0, idx)
            logits = F.linear(hidden_states_chunk, head_weight, head_bias).float()
            chunked_labels = flat_labels.index_select(0, idx).unsqueeze(0)
            chunked_logprobs = gather_logprobs(logits.unsqueeze(0), chunked_labels)
            flat_out.index_copy_(0, idx, chunked_logprobs.reshape(-1))
        return logprobs, (None, {})

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        assert self.loss_kwargs is not None, "loss_kwargs must be set before calling forward"
        if self.loss_cfg.mode == "chunk":
            logprobs, _ = self.chunk_mode(hidden_states, head_weight, head_bias, self.loss_kwargs)
        else:
            logprobs, _ = self.loss_fn(hidden_states, head_weight, head_bias, self.loss_kwargs)
        return logprobs, (None, {})


class TopKLogProbConfig(BaseLossConfig):
    """Select model Top-K tokens and compute their exact full-softmax log
    probabilities."""

    top_k: int = Field(gt=0)

    @property
    def loss_ctx_cls(self) -> type["TopKLogProbContext"]:
        return TopKLogProbContext

    @property
    def _loss_kwargs_cls(self) -> type[BaseLossKwargs]:
        return BaseLossKwargs

    def build(
        self,
        data: dict,
        sp_mesh: DeviceMesh | None = None,
        device: torch.device | str | None = None,
        *,
        like: "SequenceContext | None" = None,
    ) -> "TopKLogProbContext":
        sp_mesh, device = self._resolve_build_target(sp_mesh, device, like, DEVICE)
        del data, sp_mesh, device
        return self.loss_ctx_cls(self, self._loss_kwargs_cls())


class TopKLogProbContext(BaseLossContext):
    """Select model Top-K IDs without storing full log-softmax."""

    # Top-k mode reuses the standard loss-context return protocol:
    # - the loss slot carries selected logprobs
    # - the logits slot carries token ids
    # This keeps the model/worker plumbing unchanged, but callers must
    # interpret ModelOutputs.loss/logits according to this contract.

    loss_cfg: TopKLogProbConfig
    loss_kwargs: BaseLossKwargs

    def loss_fn(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: BaseLossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]]:
        del loss_kwargs
        logits = F.linear(hidden_states, head_weight, head_bias).float()
        selected_logits, token_ids = torch.topk(logits, k=self.loss_cfg.top_k, dim=-1)
        selected_logprobs = selected_logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        return selected_logprobs, (token_ids, {})

    def chunk_mode(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: BaseLossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]]:
        assert self.loss_cfg.chunk_size is not None, "chunk_size must be set in chunk mode"

        logprob_chunks = []
        token_id_chunks = []
        for hidden_states_chunk in torch.split(hidden_states, self.loss_cfg.chunk_size, dim=1):
            logprobs, (token_ids, _) = self.loss_fn(
                hidden_states_chunk,
                head_weight,
                head_bias,
                loss_kwargs,
            )
            logprob_chunks.append(logprobs)
            token_id_chunks.append(token_ids)
        return torch.cat(logprob_chunks, dim=1), (torch.cat(token_id_chunks, dim=1), {})

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]]:
        if self.loss_cfg.mode == "chunk":
            return self.chunk_mode(hidden_states, head_weight, head_bias, self.loss_kwargs)
        else:
            return self.loss_fn(hidden_states, head_weight, head_bias, self.loss_kwargs)
