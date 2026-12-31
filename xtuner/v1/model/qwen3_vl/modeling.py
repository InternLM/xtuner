import copy
from typing import Any, cast

import torch
import torch.distributed as dist
from packaging.version import Version
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import override

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.loss import CELossContext
from xtuner.v1.model.core import (
    DEFAULT_FLOAT8_CFG,
    BaseComposeModel,
    ModuleCompiler,
    MoEModelOutputs,
    TorchCompileOption,
    TowerSpec,
)
from xtuner.v1.model.core.compose import (
    PatchSequenceSharder,
    splice_sharded_visual_features,
    splice_visual_features,
)
from xtuner.v1.model.hf import bind_compose_checkpoint_io

from .config import Qwen3VLBaseConfig
from .projector import Qwen3VLProjector
from .vision import Qwen3VLVisionLayer


if Version(torch.__version__) >= Version("2.9.1"):
    QWEN3VL_COMPILE_CFG: dict[str, TorchCompileOption] = ModuleCompiler.normalize_compile_cfg(
        {
            Qwen3VLProjector.forward: TorchCompileOption(fullgraph=True),
            Qwen3VLVisionLayer.forward: TorchCompileOption(fullgraph=True),
            **DEFAULT_FLOAT8_CFG,
        }
    )
else:
    QWEN3VL_COMPILE_CFG = copy.deepcopy(DEFAULT_FLOAT8_CFG)


class Qwen3VLForConditionalGeneration(BaseComposeModel):
    config: Qwen3VLBaseConfig

    def __init__(self, config: Qwen3VLBaseConfig):
        self.only_llm_forward = config.only_llm_forward
        super().__init__(config)
        bind_compose_checkpoint_io(self)

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return QWEN3VL_COMPILE_CFG

    @override
    def named_towers(self) -> tuple[TowerSpec, ...]:
        # 显式声明各塔 config_scope，供 ComposeCheckpointIO 做分塔量化配置清理
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec(
                "multi_modal_projector", self.multi_modal_projector, "model-projector", config_scope="vision_config"
            ),
        )

    def get_visual_features(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, sequence_parallel_mesh: DeviceMesh | None = None
    ):
        """Encodes images into continuous embeddings that can be forwarded to
        the language model. The deepstack visual features are also returned.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(n, h)`):
                The tensors corresponding to the input images.
            grid_thw (`torch.LongTensor` of shape `(num_images, 3)`):
                The temporal, height and width of feature shape of each image in LLM.
            sequence_parallel_mesh (`DeviceMesh`, *optional*):
                The mesh to use for sequence parallelism.
        """
        image_embeds, deepstack_image_embeds = cast(Any, self.vision_tower)(
            pixel_values, grid_thw=grid_thw, sequence_parallel_mesh=sequence_parallel_mesh
        )
        # merge
        image_embeds, deepstack_image_embeds = cast(Any, self.multi_modal_projector)(
            image_embeds, deepstack_image_embeds
        )
        return image_embeds, deepstack_image_embeds

    def _splice_visual_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        visual_features: torch.Tensor,
        deepstack_visual_embeds: list[torch.Tensor],
        origin_pixel_len: int,
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Splice visual & DeepStack embeddings into ``inputs_embeds`` without
        hot-path ``.item()`` syncs."""
        assert origin_pixel_len % 4 == 0, (
            f"origin_pixel_len must be divisible by 4, but got {origin_pixel_len}. Please check dataset setting."
        )
        local_visual_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
            assert input_ids.size(0) == 1
            total_visual_tokens = origin_pixel_len // 4
            sp_group = sequence_parallel_mesh.get_group()
            input_ids_list = [torch.empty_like(input_ids) for _ in range(sequence_parallel_mesh.size())]
            dist.all_gather(input_ids_list, input_ids.contiguous(), group=sp_group)
            global_input_ids = torch.cat(input_ids_list, dim=1)
            global_visual_mask = (global_input_ids == self.config.image_token_id) | (
                global_input_ids == self.config.video_token_id
            )

            visual_features = PatchSequenceSharder.gather_merged_features(
                visual_features, total_tokens=total_visual_tokens, sp_mesh=sequence_parallel_mesh
            )
            shard_start = sequence_parallel_mesh.get_local_rank() * input_ids.shape[-1]
            # 定长 cumsum + torch.where 消除全部 SP 热路径 .item() 主机同步。
            spliced_inputs = splice_sharded_visual_features(
                inputs_embeds,
                local_visual_mask,
                global_visual_mask,
                visual_features,
                shard_start=shard_start,
                expected_count=total_visual_tokens,
            )
            spliced_deepstack: list[torch.Tensor] = []
            if deepstack_visual_embeds:
                zero_residual = spliced_inputs.new_zeros(spliced_inputs.shape)
                for deepstack_embed in deepstack_visual_embeds:
                    gathered_ds = PatchSequenceSharder.gather_merged_features(
                        deepstack_embed, total_tokens=total_visual_tokens, sp_mesh=sequence_parallel_mesh
                    )
                    spliced_deepstack.append(
                        splice_sharded_visual_features(
                            zero_residual,
                            local_visual_mask,
                            global_visual_mask,
                            gathered_ds,
                            shard_start=shard_start,
                            expected_count=total_visual_tokens,
                        )
                    )
            return spliced_inputs, spliced_deepstack, local_visual_mask

        expected_count = int(visual_features.shape[0])
        if expected_count == 1:
            # PyTorch boolean index_put 会把 (1, H) 静默广播到任意占位符数（含 0 或 >=2）；
            # 仅对 count==1 显式校验，常规训练 count>=2 热路径 0 次 .item() 同步。
            n_visual_tokens = int(local_visual_mask.sum().item())
            if n_visual_tokens != 1:
                raise ValueError(
                    f"Visual features and image|video tokens do not match: tokens: {n_visual_tokens}, features {expected_count}"
                )
        try:
            spliced_inputs = splice_visual_features(
                inputs_embeds, local_visual_mask, visual_features, expected_count=expected_count
            )
        except RuntimeError as exc:
            # 正常路径 0 次 .item() 同步；仅在占位符数量不匹配抛出 RuntimeError 时回读计数转抛 ValueError。
            n_visual_tokens = int(local_visual_mask.sum().item())
            if n_visual_tokens != expected_count:
                raise ValueError(
                    f"Visual features and image|video tokens do not match: tokens: {n_visual_tokens}, features {expected_count}"
                ) from exc
            raise
        return spliced_inputs, deepstack_visual_embeds, local_visual_mask

    def _prepare_llm_inputs(
        self,
        seq_ctx: SequenceContext,
    ) -> tuple[torch.FloatTensor, list[torch.Tensor] | None, torch.Tensor | None]:
        input_ids = seq_ctx.input_ids
        pixel_values = seq_ctx.pixel_values
        image_grid_thw = seq_ctx.image_grid_thw
        sequence_parallel_mesh = seq_ctx.sequence_parallel_mesh

        inputs_embeds = self.language_model.embed_tokens(input_ids)  # type: ignore

        if pixel_values is not None:
            assert self.only_llm_forward is False, (
                "only_llm_forward is True, but pixel_values is not None. Please check your config setting."
            )
            assert image_grid_thw is not None
            assert input_ids is not None
            visual_embeds, deepstack_visual_embeds = self.get_visual_features(
                pixel_values, image_grid_thw, sequence_parallel_mesh
            )
            # 脏样本与截断残片已在 Collator (ACL 3) 过滤回退；此处计数不匹配必为上游或模型契约缺陷，直接 fail-fast 抛 ValueError。
            inputs_embeds, deepstack_visual_embeds, visual_pos_masks = self._splice_visual_embeddings(
                inputs_embeds,
                input_ids,
                visual_features=visual_embeds,
                deepstack_visual_embeds=deepstack_visual_embeds,
                sequence_parallel_mesh=sequence_parallel_mesh,
                origin_pixel_len=pixel_values.size(0),
            )
        else:
            if not self.only_llm_forward:
                pixel_values_dump = torch.randn(4, 1536, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                # 网格留 CPU，与 SequenceContext CPU 网格契约一致。
                image_grid_thw = torch.tensor([[1, 2, 2]], device="cpu")
                viusal_embeds, deepstack_visual_embeds = self.get_visual_features(pixel_values_dump, image_grid_thw)
                inputs_embeds = inputs_embeds + viusal_embeds.sum() * 0.0
                for deepstack_visual_embed in deepstack_visual_embeds:
                    inputs_embeds = inputs_embeds + deepstack_visual_embed.sum() * 0.0

            deepstack_visual_embeds = None
            visual_pos_masks = None

        if deepstack_visual_embeds is not None and len(deepstack_visual_embeds) == 0:
            assert seq_ctx.position_ids is not None
            assert seq_ctx.position_ids.ndim in (2, 3), (
                f"position_ids must be 2-dim or 3-dim when deepstack_visual_embeds is None,"
                f" but got {seq_ctx.position_ids.ndim}"
            )
            deepstack_visual_embeds = None
            visual_pos_masks = None
        return inputs_embeds, deepstack_visual_embeds, visual_pos_masks

    def forward(
        self, seq_ctx: SequenceContext | list[SequenceContext], loss_ctx: dict[str, CELossContext] | None = None
    ) -> MoEModelOutputs:
        def _attach_deepstack(single_seq_ctx: SequenceContext) -> SequenceContext:
            inputs_embeds, deepstack_visual_embeds, visual_pos_masks = self._prepare_llm_inputs(single_seq_ctx)
            # 先剥离上游携带的旧 DeepStack 派生嵌入，仅在当前视觉特征有效时挂载新值
            base_extras = {k: v for k, v in single_seq_ctx.extras.items() if k != "deepstack"}
            lang_ctx = single_seq_ctx.copy(inputs_embeds=inputs_embeds, extras=base_extras)
            if deepstack_visual_embeds is not None and visual_pos_masks is not None:
                lang_ctx = lang_ctx.with_extra(
                    "deepstack",
                    DeepStackExtra(visual_embeds=deepstack_visual_embeds, visual_pos_masks=visual_pos_masks),
                )
            return lang_ctx

        lang_seq_ctx: SequenceContext | list[SequenceContext]
        if isinstance(seq_ctx, list):
            lang_seq_ctx = [_attach_deepstack(single_seq_ctx) for single_seq_ctx in seq_ctx]
        else:
            lang_seq_ctx = _attach_deepstack(seq_ctx)
        return cast(MoEModelOutputs, cast(Any, self.language_model)(lang_seq_ctx, loss_ctx))
