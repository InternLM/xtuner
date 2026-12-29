# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.3-Flash compose model, see doc/xtuner_glm5p3flash_design.md F6.

Splice uses ``mm_token_type_ids`` (1=image, 2=video) to place visual features, never
``input_ids == video_token_id`` -- that token is only a pre-expansion chat-template marker and
never appears in the tokenized sequence (design doc F1.b). Contract boundary:
- SP=1 raises ``ValueError`` immediately on any placeholder-count mismatch (including ``count == 1``);
  this module never swallows mismatches with a bare ``except Exception: continue`` (design doc §16.2).
- SP>1 uses the fixed-shape zero-sync primitive ``splice_sharded_visual_features`` to avoid all CUDA
  host syncs, relying on the upstream ACL 3 collator (``Glm53VLPackAdapter``) to enforce global
  placeholder/feature count alignment on CPU and checking only host-side ``expected_count`` shape metadata.
"""

from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossContext
from xtuner.v1.model_core import MoEModelOutputs, TorchCompileOption, TowerSpec
from xtuner.v1.model_core.compose import BaseComposeModel
from xtuner.v1.model_core.vision_sp import splice_sharded_visual_features, splice_visual_features
from xtuner.v1.model_hf import bind_compose_checkpoint_io
from xtuner.v1.utils import log_rank0

from .config import Glm53BaseConfig
from .text import Glm53TextMoE
from .vision_utils import flatten_video_grid_thw


GLM53_COMPILE_CFG: dict[str, TorchCompileOption] = {}


def _count_grid_features(grid_thw: torch.Tensor, merge_unit: int) -> int:
    """Count merged visual tokens from ``[N, 3]`` grids on host (0 D2H syncs for CPU grids)."""
    grid_cpu = grid_thw if grid_thw.device.type == "cpu" else grid_thw.detach().cpu()
    return sum((int(t) * int(h) * int(w)) // merge_unit for t, h, w in grid_cpu.tolist())


class Glm53ForConditionalGeneration(BaseComposeModel):
    config: Glm53BaseConfig
    language_model: Glm53TextMoE
    vision_tower: Any
    multi_modal_projector: Any

    def __init__(self, config: Glm53BaseConfig) -> None:
        self.only_llm_forward = config.only_llm_forward
        if self.only_llm_forward:
            config.freeze_vision = True
            config.freeze_projector = True
            log_rank0.warning("only_llm_forward is True, vision and projector will be frozen.")
        checkpoint_io = bind_compose_checkpoint_io(self)
        super().__init__(config, checkpoint_io=checkpoint_io)

    @override
    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec(
                "multi_modal_projector", self.multi_modal_projector, "model-projector", config_scope="vision_config"
            ),
        )

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return GLM53_COMPILE_CFG

    def get_visual_features(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        """Encode patches into language-width visual features.

        Under sequence parallelism the tower shards the patch sequence merge-aligned, so both the
        tower and the projector run on this rank's shard only; the caller gathers the features.

        Args:
            pixel_values (torch.Tensor): Raw patches ``[num_patches, patch_dim]``.
            grid_thw (torch.Tensor): Per-image ``[t, h, w]`` rows, video already expanded.
            sequence_parallel_mesh (DeviceMesh | None): The sequence-parallel mesh, if any.

        Returns:
            torch.Tensor: Visual features; this rank's shard when sequence parallel is active.
        """
        hidden_states = self.vision_tower(pixel_values, grid_thw, sequence_parallel_mesh)
        return self.multi_modal_projector(hidden_states)

    def _gather_visual_features(
        self, features: torch.Tensor, num_features: int, sequence_parallel_mesh: DeviceMesh
    ) -> torch.Tensor:
        """Reassemble the globally-ordered visual features from every SP rank's
        shard.

        The tower pads the patch sequence up to a multiple of ``sp_size * merge_unit``, so the
        gathered features carry trailing padding rows that `num_features` trims off. The gather is
        the autograd-aware one: its backward reduce-scatters, handing each rank the gradient of
        exactly the shard it produced.
        """
        gathered = distF.all_gather(features, group=sequence_parallel_mesh.get_group())
        return torch.cat(gathered, dim=0)[:num_features]

    def _splice(
        self,
        inputs_embeds: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        features: torch.Tensor,
        num_features: dict[int, int],
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        """Write the pack's visual features over their placeholder positions without hot-path ``.item()`` syncs.

        ``features`` comes from a single tower call over ``[image patches; video patches]``, so its
        rows are the modalities in that order, ``num_features`` of each. Contract boundary:
        - SP=1 calls ``splice_visual_features`` directly with zero ``.item()`` syncs on normal
          ``count >= 2`` hot paths (and guards ``count == 1`` explicitly against PyTorch dim-0 broadcast),
          raising ``ValueError`` with the exact placeholder count on any mismatch.
        - SP>1 gathers ``mm_token_type_ids`` and ``features`` once and calls fixed-shape zero-sync
          ``splice_sharded_visual_features`` (``cumsum`` + ``torch.where``), eliminating all CUDA host
          syncs; global placeholder count parity is enforced upstream by the ACL 3 collator
          (``Glm53VLPackAdapter``), and only host-side ``expected_count`` shape metadata is checked here.
        """
        # 在 SP gather 前检查本 rank 的 token / 模态标记分片，避免落入底层布尔索引异常。
        if mm_token_type_ids.shape != inputs_embeds.shape[:-1]:
            raise ValueError(
                f"mm_token_type_ids shape {tuple(mm_token_type_ids.shape)} != token shape "
                f"{tuple(inputs_embeds.shape[:-1])}; pack lost modality alignment "
                "(see SequenceContext.cat / split)"
            )
        sp_size = sequence_parallel_mesh.size() if sequence_parallel_mesh is not None else 1
        out = inputs_embeds
        offset = 0
        if sp_size > 1:
            assert sequence_parallel_mesh is not None
            gathered = [torch.empty_like(mm_token_type_ids) for _ in range(sp_size)]
            dist.all_gather(gathered, mm_token_type_ids.contiguous(), group=sequence_parallel_mesh.get_group())
            global_mm_token_type_ids = torch.cat(gathered, dim=-1)
            features = self._gather_visual_features(features, sum(num_features.values()), sequence_parallel_mesh)
            shard_start = sequence_parallel_mesh.get_local_rank() * mm_token_type_ids.shape[-1]
            for modality, count in num_features.items():
                modality_features = features[offset : offset + count]
                offset += count
                # 定长 cumsum + torch.where 消除全部 CUDA 主机同步；全局占位符计数由上游 ACL 3 Collator 保证。
                out = splice_sharded_visual_features(
                    out,
                    mm_token_type_ids == modality,
                    global_mm_token_type_ids == modality,
                    modality_features,
                    shard_start=shard_start,
                    expected_count=count,
                )
            return out

        def _mismatch_error(mod: int, n_tokens: int, expected: int) -> ValueError:
            return ValueError(
                f"GLM-5.3-Flash modality={mod} placeholder count {n_tokens} != visual feature "
                f"count {expected}. Refusing to continue training on a corrupted splice (design doc "
                "§16.2 -- unlike Qwen3-VL, this is not caught and skipped)."
            )

        for modality, count in num_features.items():
            modality_features = features[offset : offset + count]
            offset += count
            mask = mm_token_type_ids == modality
            if count == 1:
                # PyTorch boolean index_put 会把 (1, hidden) 静默广播到任意 n_tokens（含 0 或 >=2）；
                # 仅对 count==1 显式校验，真实训练图像 count>=2 热路径仍保持 0 次 .item() 同步。
                n_tokens = int(mask.sum().item())
                if n_tokens != 1:
                    raise _mismatch_error(modality, n_tokens, count)
            try:
                out = splice_visual_features(out, mask, modality_features, expected_count=count)
            except RuntimeError as exc:
                # 正常路径（count >= 2）0 次 .item() 同步；仅在占位符数量不匹配抛出 RuntimeError 时回读真实计数转抛 ValueError。
                n_tokens = int(mask.sum().item())
                if n_tokens != count:
                    raise _mismatch_error(modality, n_tokens, count) from exc
                raise
        return out

    def _prepare_llm_inputs(self, seq_ctx: SequenceContext) -> torch.Tensor:
        # Under SP every rank holds the same sample, split along the sequence: `input_ids` and
        # `mm_token_type_ids` are this rank's slice, the tower shards the patches merge-aligned,
        # and `_splice` gathers the features back before writing this rank's share.
        sp_mesh = seq_ctx.sequence_parallel_mesh
        input_ids = seq_ctx.input_ids
        assert input_ids is not None
        inputs_embeds = self.language_model.embed_tokens(input_ids)  # type: ignore[attr-defined]

        has_image = seq_ctx.pixel_values is not None
        has_video = seq_ctx.pixel_values_videos is not None

        if not has_image and not has_video:
            if not self.only_llm_forward:
                # Dummy visual forward so every FSDP rank materializes/updates vision+projector
                # params symmetrically even on a pure-text micro-batch (design doc F6 point 4).
                # 2x2 grid (4 raw patches) is the smallest valid input: one spatial_merge_size
                # block, so the projector's downsample/merger see exactly one output token.
                patch_embed = self.vision_tower.patch_embed
                merge = self.vision_tower.spatial_merge_size
                patch_dim = patch_embed.in_channels * patch_embed.temporal_patch_size * patch_embed.patch_size**2
                dummy_pixel_values = torch.randn(
                    merge * merge, patch_dim, device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                # Keep on CPU; vision_tower consumes grid_thw metadata on CPU.
                dummy_grid_thw = torch.tensor([[1, merge, merge]], device="cpu")
                dummy_feats = self.get_visual_features(dummy_pixel_values, dummy_grid_thw)
                inputs_embeds = inputs_embeds + dummy_feats.sum() * 0.0
            return inputs_embeds

        assert not self.only_llm_forward, "only_llm_forward is True, but pixel_values/pixel_values_videos is not None."
        assert seq_ctx.mm_token_type_ids is not None, (
            "mm_token_type_ids is required to splice visual features; input_ids == video_token_id "
            "cannot be used post-expansion (design doc F1.b/§16.2)."
        )
        # Kept as [batch, seq] (not squeezed) so boolean-indexing inputs_embeds[mask] collapses
        # the matching leading dims instead of indexing along the batch dim. Under SP this is
        # this rank's slice, split alongside input_ids; `_splice` reconciles it with the features.
        mm_token_type_ids = seq_ctx.mm_token_type_ids

        # A *sample* never mixes image and video -- the tokenize fn rejects that (F1.b) -- but a
        # *pack* routinely holds an image sample next to a video sample, and this is the pack.
        #
        # The tower runs exactly once per pack, whatever mix of modalities it holds. Under FSDP each
        # tower call issues the tower's parameter all-gathers across every rank, and which
        # modalities a pack holds is per-rank data: running the tower once per modality made a rank
        # holding both call it twice while its peers called it once, desynchronizing those
        # all-gathers and hanging the job (NCCL watchdog on the tower's root unit,
        # patch_embed + post_layernorm). One call over the concatenated patches keeps every rank's
        # collective sequence identical -- the same reason the pure-text path above runs a dummy.
        merge_unit = self.vision_tower.spatial_merge_size**2
        pixel_values: list[torch.Tensor] = []
        grid_thw: list[torch.Tensor] = []
        num_features: dict[int, int] = {}
        if has_image:
            assert seq_ctx.image_grid_thw is not None
            pixel_values.append(seq_ctx.pixel_values)  # type: ignore[arg-type]
            grid_thw.append(seq_ctx.image_grid_thw)
            num_features[1] = _count_grid_features(seq_ctx.image_grid_thw, merge_unit)
        if has_video:
            assert seq_ctx.video_grid_thw is not None
            flat_grid_thw = flatten_video_grid_thw(seq_ctx.video_grid_thw)
            pixel_values.append(seq_ctx.pixel_values_videos)  # type: ignore[arg-type]
            grid_thw.append(flat_grid_thw)
            num_features[2] = _count_grid_features(flat_grid_thw, merge_unit)
        # A single-modality pack (the common case) already holds the final tensor; reuse it
        # instead of paying a full torch.cat copy of every patch. Reuse shares storage with the
        # pack/dataset source, so the tower path must stay read-only: any in-place op on the media
        # tensor would silently corrupt the dataset. Pinned by
        # test_image_only_pack_feeds_tower_without_copy.
        flat_pixel_values = pixel_values[0] if len(pixel_values) == 1 else torch.cat(pixel_values)
        flat_grid_thw = grid_thw[0] if len(grid_thw) == 1 else torch.cat(grid_thw)
        features = self.get_visual_features(flat_pixel_values, flat_grid_thw, sp_mesh)
        return self._splice(inputs_embeds, mm_token_type_ids, features, num_features, sp_mesh)

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: dict[str, CELossContext] | None = None,
    ) -> MoEModelOutputs:
        if isinstance(seq_ctx, list):
            lang_seq_ctx: SequenceContext | list[SequenceContext] = [
                single.copy(inputs_embeds=self._prepare_llm_inputs(single)) for single in seq_ctx
            ]
        else:
            lang_seq_ctx = seq_ctx.copy(inputs_embeds=self._prepare_llm_inputs(seq_ctx))
        return self.language_model(lang_seq_ctx, loss_ctx)
