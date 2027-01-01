from pathlib import Path
from typing import Iterator, Optional, cast
from uuid import uuid4

import torch
from pydantic import BaseModel, ConfigDict, Field

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.datasets.dataloader import Dataloader
from xtuner.v1.rl.observability.sampling import sample_group
from xtuner.v1.rl.replay_buffer import ReplayBuffer
from xtuner.v1.rl.utils.ray_utils import put_to_ray
from xtuner.v1.utils import XTUNER_DETERMINISTIC
from xtuner.v1.utils.logger import get_logger


logger = get_logger(__name__)


class SamplerConfig(BaseModel):
    """Configuration for sampling prompts into rollout groups.

    ``SamplerConfig`` wraps a dataloader configuration and controls how many
    rollout samples are generated from the same prompt. The sampler first tries
    to reuse eligible replay-buffer samples and falls back to the dataloader
    when no reusable sample is available.

    Args:
        dataloader_cfg (DataloaderConfig): Dataset dataloader configuration
            that yields ``RolloutState`` prompts.
        prompt_repeat_k (int): Number of rollout samples to create for each
            prompt. This is commonly the GRPO group size. Defaults to 1.
        media_dtype (torch.dtype | None): Transport dtype applied to
            floating-point image/video pixel payloads before ``ray.put``,
            matching SFT's ``glm53_vl_sft_collator``. Defaults to
            ``torch.bfloat16``; set ``torch.float32`` (or ``None``) when
            training a vision tower in fp32, or ``torch.float16`` for fp16.

    **Examples:**

    Example sampler for an 8-response group::

        config = SamplerConfig(
            dataloader_cfg=dataloader_cfg,
            prompt_repeat_k=8,
        )
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    dataloader_cfg: DataloaderConfig
    prompt_repeat_k: int = Field(default=1, ge=1)
    media_dtype: torch.dtype | None = torch.bfloat16
    audit_directory: Path | None = None
    audit_run_id: str = ""

    def build(
        self, tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast | str, replay_buffer: ReplayBuffer
    ) -> "Sampler":
        if isinstance(tokenizer, str):
            tokenizer_obj = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        else:
            tokenizer_obj = tokenizer
        dataloader = self.dataloader_cfg.build(
            tokenizer=tokenizer_obj, dp_mesh=None, global_batch_size=1, micro_batch_size=1, seed=1
        )
        sampler = Sampler(
            dataloader=dataloader,
            prompt_repeat_k=self.prompt_repeat_k,
            replay_buffer=replay_buffer,
            media_dtype=self.media_dtype,
        )
        sampler.audit_directory = self.audit_directory
        sampler.audit_run_id = self.audit_run_id
        return sampler


class _DatasetSampler:
    def __init__(
        self,
        dataloader: Dataloader,
        prompt_repeat_k: int,
        *,
        media_dtype: torch.dtype | None = torch.bfloat16,
    ):
        self.dataloader = dataloader
        self.dataloader_iter: Optional[Iterator] = None
        self.cur_epoch = 0
        self.prompt_repeat_k = prompt_repeat_k
        self.media_dtype = media_dtype
        self._consumed_samples: int = 0
        self._resume_epoch_ready = False

    def __len__(self) -> int:
        return len(self.dataloader)

    def sample_from_dataloader(self) -> list[RolloutState]:
        if self.dataloader_iter is None:
            self.dataloader_iter = iter(self.dataloader)
        assert self.dataloader_iter is not None
        try:
            data = cast(RolloutState, next(self.dataloader_iter)[0])
            data = put_to_ray(data, media_dtype=self.media_dtype)

        except StopIteration:
            self.cur_epoch += 1
            self.dataloader.set_epoch(self.cur_epoch)
            self.dataloader_iter = iter(self.dataloader)
            data = cast(RolloutState, next(self.dataloader_iter)[0])
            data = put_to_ray(data, media_dtype=self.media_dtype)

        self._resume_epoch_ready = False
        group_id = self._consumed_samples
        rollout_id_base = self._consumed_samples * self.prompt_repeat_k

        # 克隆体与源模板始终同指一份 mm_info；即使 K=1 也不能在丢弃克隆体时释放模板仍在用的 Ref。
        share_mm_info = data.mm_info is not None
        group_data = []
        for item_idx in range(self.prompt_repeat_k):
            rollout_id = rollout_id_base + item_idx
            # A fresh Attempt owns its identity and top-level extra_fields before routing,
            # tracing or observation; read-only prompt payloads stay shared with its siblings.
            new_data = data.clone_for_attempt(
                group_id=group_id,
                rollout_id=rollout_id,
                session_id=rollout_id if XTUNER_DETERMINISTIC else uuid4().int,
                share_mm_info=share_mm_info,
            )
            group_data.append(new_data)
        self._consumed_samples += 1
        return cast(list[RolloutState], group_data)


class Sampler(_DatasetSampler):
    audit_directory: Path | None = None
    audit_run_id: str = ""
    _DATALOADER_FILE = "dataloader"

    def __init__(
        self,
        dataloader: Dataloader,
        prompt_repeat_k: int,
        replay_buffer: ReplayBuffer,
        *,
        media_dtype: torch.dtype | None = torch.bfloat16,
    ):
        super().__init__(dataloader, prompt_repeat_k, media_dtype=media_dtype)
        self.replay_buffer = replay_buffer

    async def sample(self, task_name: str, group_status: list[Status] | None = None) -> list[RolloutState]:
        for status in group_status or []:
            buffer_data = await self.replay_buffer.get(1, task_name=task_name, group_status=status)
            if buffer_data:
                return buffer_data[0]
        group = self.sample_from_dataloader()
        if self.audit_directory is not None:
            sample_group(self.audit_directory, self.audit_run_id, task_name, group)
        return group

    def save(self, checkpoint_path: Path | str) -> None:
        """Save the sampler's dataloader state to checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        dataloader_state = self.dataloader.get_state_dict()
        dataloader_state["rollout_group_count"] = self._consumed_samples
        next_epoch = self.cur_epoch
        if (
            dataloader_state["sampler"]["step"] == 0
            and dataloader_state.get("total_consumed_samples", 0) > 0
            and not self._resume_epoch_ready
        ):
            next_epoch += 1
        # Persist the logical next epoch without changing the running iterator.
        dataloader_state["rollout_next_epoch"] = next_epoch
        torch.save(dataloader_state, checkpoint_path / self._DATALOADER_FILE)

    def resume(self, checkpoint_path: Path | str) -> None:
        """Resume the sampler's dataloader state from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        dataloader_path = checkpoint_path / self._DATALOADER_FILE
        if not dataloader_path.exists():
            logger.warning(f"Dataloader state {dataloader_path} not found, skipping resume.")
            return
        state = torch.load(dataloader_path, map_location="cpu")
        self.dataloader.load_state_dict(state)
        # The dataloader cursor is epoch-local; rollout/group IDs are global.
        # Legacy checkpoints already persist cumulative delivered samples.
        self._consumed_samples = state.get(
            "rollout_group_count", state.get("total_consumed_samples", state["sampler"]["step"])
        )
        saved_epoch = state["sampler"]["epoch"]
        # Legacy epoch-boundary checkpoints wrap the cursor before advancing
        # the epoch. New checkpoints persist the logical next epoch explicitly.
        boundary = state["sampler"]["step"] == 0 and state.get("total_consumed_samples", 0) > 0
        self.cur_epoch = state.get("rollout_next_epoch", saved_epoch + int(boundary))
        if self.cur_epoch != saved_epoch:
            self.dataloader.set_epoch(self.cur_epoch)
        self._resume_epoch_ready = state["sampler"]["step"] == 0
        self.dataloader_iter = iter(self.dataloader)
