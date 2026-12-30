from __future__ import annotations

from typing import Any, cast

import torch
import torch.distributed as dist

from xtuner.v1.model.core.base import CheckpointService
from xtuner.v1.model.core.compose import BaseComposeConfig
from xtuner.v1.utils import get_device, get_torch_device_module

from .data import RolloutWeightUpdateInfo, WeightUpdateBatch


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def _bound_checkpoint_io(model: Any) -> CheckpointService:
    cio = getattr(model, "checkpoint_io", None) or getattr(model, "_checkpoint_io", None)
    if cio is None:
        raise RuntimeError(
            f"{type(model).__name__} has no bound CheckpointService; "
            "call bind_checkpoint_io() or build the model from an HF-aware Config before weight sync."
        )
    return cast(CheckpointService, cio)


class WeightIterator:
    def __init__(
        self,
        *,
        config: Any,
        engine: Any,
        rollout_info: RolloutWeightUpdateInfo,
        global_hf_keys_mapping_cache: dict[str, list[str]],
    ):
        self.config = config
        self._engine = engine
        self.rollout_info = rollout_info
        self._global_hf_keys_mapping_cache = global_hf_keys_mapping_cache
        self.ep_gather_count = 0

    def iter_batch_groups(self):
        # Export path depends on rollout protocol: turbomind consumes layer-wise batches,
        # compose models update submodules in order, and plain models use HF-style batches.
        if self.rollout_info.transport_type == "ipc" and self.rollout_info.backend == "turbomind":
            yield self.iter_layer_batches()
            return

        if isinstance(self.config.model_cfg, BaseComposeConfig):
            # Compose towers declare themselves via `iter_weight_sync_towers` (3-tower VLM or
            # 4-tower Omni, skipping `None` towers). `language_only` is set for LMDeploy
            # `language_model_only` where vision modules are parameter-free dummies on rollout.
            extra_rollout_config = getattr(self.rollout_info.rollout_config, "extra_rollout_config", None) or {}
            language_only = self.rollout_info.backend == "pytorch" and bool(
                extra_rollout_config.get("lmdeploy_language_model_only", False)
            )
            towers = self._engine.model.iter_weight_sync_towers(language_only=language_only)
            # Only the last exported compose submodule sends the final update marker.
            for idx, (submodule, _) in enumerate(towers):
                yield self.iter_hf_batches(submodule=submodule, final_update=idx == len(towers) - 1)
            return

        yield self.iter_hf_batches(final_update=True)

    def _resolve_fused_topology(
        self, model: Any, cio: CheckpointService
    ) -> tuple[dist.ProcessGroup | None, tuple[int, int] | None]:
        cio.ensure_load_spec_initialized()
        has_fused = any(load_spec.is_fused for load_spec in cio.load_spec_mapping.values())
        if not has_fused or self.rollout_info.transport_type != "ipc" or self.rollout_info.ep <= 1:
            return None, None
        ep_mesh = getattr(model, "ep_mesh", None)
        ep_mesh_size = ep_mesh.size() if ep_mesh is not None else 0
        ep_group = ep_mesh.get_group() if ep_mesh is not None and ep_mesh_size > 1 else None
        target_rank = self.rollout_info.inference_engine_parallel_rank
        target_size = self.rollout_info.inference_engine_parallel_size
        assert target_rank is not None, "IPC rollout target for current train rank is not resolved."
        assert target_size is not None, "IPC rollout target size for current train rank is not resolved."

        # Preserve the train EP shard only when it is exactly the rollout target shard.
        # Other topologies reconstruct globally, then select the rollout-owned expert key range.
        if ep_group is not None and target_size == ep_mesh_size and target_rank == dist.get_rank(ep_group):
            return ep_group, None
        self.ep_gather_count += 1
        return None, (target_rank, target_size)

    @torch.no_grad()
    def iter_hf_batches(self, submodule=None, final_update=False):
        """Update the model weights through the deep CheckpointService
        streaming API."""

        model = self._engine.model
        if submodule:
            model = getattr(model, submodule)

        bucket_size = int(self.config.update_weight_bucket_size_in_gb * 1024**3)
        train_enable_ep = model.fsdp_config is not None and model.fsdp_config.ep_size > 1
        cio = _bound_checkpoint_io(model)
        preserved_fused_shard_group, target_fused_key_partition = self._resolve_fused_topology(model, cio)

        for state_dict, _is_last_tower in cio.iter_hf_buckets(
            dtype=torch.bfloat16,
            device=DEVICE,
            bucket_size=bucket_size,
            preserved_fused_shard_group=preserved_fused_shard_group,
            target_fused_key_partition=target_fused_key_partition,
        ):
            yield WeightUpdateBatch(state_dict, train_enable_ep=train_enable_ep, finished=False)

        # pytorch and vLLM use an empty final update as an end marker; SGLang and
        # turbomind do not consume this marker.
        if self.rollout_info.backend in ("pytorch", "vllm") and final_update:
            yield WeightUpdateBatch({}, train_enable_ep=train_enable_ep, finished=True)

        if hasattr(DEVICE_MODULE, "empty_cache"):
            DEVICE_MODULE.empty_cache()

    @torch.no_grad()
    def iter_layer_batches(self):
        """Update model weights layer-by-layer through CheckpointService."""

        model = self._engine.model
        if hasattr(DEVICE_MODULE, "empty_cache"):
            DEVICE_MODULE.empty_cache()

        if isinstance(model.config, BaseComposeConfig):
            # TODO: support float8 for vision compose model.
            dtype = torch.bfloat16
            language_model = getattr(model, "language_model", model)
        elif model.config.float8_cfg is not None and model.config.float8_cfg.enable_float8:
            dtype = torch.float8_e4m3fn
            language_model = model
        else:
            dtype = torch.bfloat16
            language_model = model

        if getattr(getattr(language_model, "config", None), "model_type", None) == "deepseek_v41":
            raise NotImplementedError(
                "DeepSeek-V4.1 does not support layer-wise weight sync (`iter_layer_batches`): the "
                "row-sharded Engram tables and the shared CSA² layout are only exported by the HF path"
            )

        cio = _bound_checkpoint_io(model)
        for state_dict in cio.iter_layer_hf_batches(save_dtype=dtype):
            if state_dict:
                yield WeightUpdateBatch(state_dict)

        if self.rollout_info.backend in ("pytorch", "vllm"):
            yield WeightUpdateBatch({}, finished=True)

        if hasattr(DEVICE_MODULE, "empty_cache"):
            DEVICE_MODULE.empty_cache()
