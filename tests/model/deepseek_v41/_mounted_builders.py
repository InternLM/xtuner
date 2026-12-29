"""DeepSeek-V4.1 family-local mounted-disk F3 twin and media sample builders.

Migrated out of shared ``tests/model/_mounted_conformance.py`` so single-model AutoModel twin wiring,
``.scale`` E8M0 weight dequantization, and ``V41ImageMarkersExtra`` sample construction remain scoped
strictly inside ``tests/model/deepseek_v41/``.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from model._mounted_conformance import (
    configure_eager_backends,
    cpu_kernel_shims,
    load_hf_safetensors_into_memory,
    load_xt_model_from_disk,
    local_cuda_device,
    materialize_reduced_hf_checkpoint,
    move_loss_ctx_to_device,
)
from model.deepseek_v41._helpers.deepseek_v41_automodel import load_automodel_deepseek_v41
from model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra, image_span
from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig, DeepseekV41Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2Carry, CSA2StaticMeta
from xtuner.v1.model.deepseek_v41.text import _DeepseekV41Carry, _DeepseekV41StaticMeta
from xtuner.v1.model.deepseek_v41.weight_dequant import dequantize_released_weight
from xtuner.v1.model_core.base import BaseModel
from xtuner.v1.utils import IGNORE_INDEX


def _load_automodel_without_shadowing_tests() -> Any:
    """Append ``XTUNER_TEST_AUTOMODEL_DIR`` to the tail of ``sys.path`` before loading AutoModel.

    ``deepseek_v41_automodel._import_reference`` prepends ``automodel_dir`` at ``sys.path[0]`` if absent;
    because AutoModel ships its own top-level ``tests/`` package, prepending it would shadow XTuner's
    ``tests.model.*`` in subsequent ``mp.spawn`` workers (M3/SP/EP/DP2EP). Appending it first avoids the
    prepend while still exposing ``nemo_automodel``.
    """
    automodel_dir = os.environ.get("XTUNER_TEST_AUTOMODEL_DIR")
    if automodel_dir and automodel_dir not in sys.path:
        sys.path.append(automodel_dir)
    return load_automodel_deepseek_v41()


def build_v41_hygiene_samples() -> tuple[Any, ...]:
    """Build DeepSeek-V4.1 StaticMeta / Carry / Extras samples for the FSDP2 non-dataclass hygiene gate."""
    base_meta = CSA2StaticMeta(doc_offsets=(0, 4), doc_spans=((0, 4),))
    csa2_carry = CSA2Carry(
        compressed_kv=torch.zeros(1, 2, 4),
        index_keys=torch.zeros(1, 2, 4),
        topk_indices=torch.zeros(1, 4, 2, dtype=torch.long),
    )
    return (
        _DeepseekV41StaticMeta(base_meta, plan=None),
        base_meta,
        V41ImageMarkersExtra(markers=torch.tensor([[-1, 0, 1, 3]], dtype=torch.long)),
        csa2_carry,
        _DeepseekV41Carry(pre_mix=torch.zeros(1, 4, 4), csa2=csa2_carry),
    )


def _dequantize_v41_scale(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return dequantize_released_weight(weight, scale, dtype=torch.bfloat16)


def dsv41_torch_moe_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    """``forward_fn`` for DeepSeek-V4.1 reduced gates: pure-torch expert loop replaces grouped GEMM."""
    with torch_moe_path(), cpu_kernel_shims():
        return model(seq_ctx, loss_ctx)


@dataclass(frozen=True)
class DeepSeekV41MediaSampleBuilder:
    """``MediaSampleBuilder`` implementation for DeepSeek-V4.1 VLM internal I-gates (CPU ``image_grid_thw``)."""

    rows: int = 4
    cols: int = 6
    pixel_std: float = 0.4
    # 平滑低频空间块更接近真实图像分布，避免 32 层 SigLIP 视觉塔把 i.i.d. 白噪声放大成 BF16/FP4 边界尖刺。
    smooth_pixels: bool = True
    # 选取避开 L0+L20+L21+L24 四层实盘权重 FP8/FP4 量化中点与 BF16 top-6 路由边界平票的确定性样本种子。
    twin_specs: tuple[tuple[int, int, int], ...] = ((9, 3, 3), (6, 3, 3))

    def build_twin_samples(
        self,
        *,
        raw_cfg: Mapping[str, Any],
        hf_model: nn.Module,
        xt_model: BaseModel,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[tuple[SequenceContext, Any]]:
        del hf_model
        vc = raw_cfg["vision_config"]
        patch_size = int(vc["patch_size"])
        downsample_ratio = int(vc["downsample_ratio"])
        tcfg = getattr(xt_model.config, "text_config", xt_model.config)
        vocab_size = int(getattr(tcfg, "vocab_size"))
        image_token_id = int(getattr(xt_model.config, "image_token_id", int(raw_cfg.get("image_token_id", 129264))))
        lo = 8
        hi = max(lo + 2, min(vocab_size - 8, image_token_id))

        def make_row(seed: int, rows: int, cols: int) -> tuple[SequenceContext, Any]:
            g = torch.Generator().manual_seed(seed)
            span_ids, span_markers = image_span(
                -(-rows // downsample_ratio), -(-cols // downsample_ratio), image_token_id
            )
            text_before, text_after = 4, 8
            ids_list = (
                torch.randint(lo, hi, (text_before,), generator=g).tolist()
                + span_ids
                + torch.randint(lo, hi, (text_after,), generator=g).tolist()
            )
            markers_list = [TEXT] * text_before + span_markers + [TEXT] * text_after
            seq_len = len(ids_list)
            ids = torch.tensor([ids_list], dtype=torch.long, device=device)
            markers = torch.tensor([markers_list], dtype=torch.long, device=device)
            mm_types = torch.full((1, seq_len), int(ModalityId.TEXT), dtype=torch.long, device=device)
            mm_types[markers != TEXT] = int(ModalityId.IMAGE)
            labels = torch.full((1, seq_len), IGNORE_INDEX, dtype=torch.long, device=device)
            for t in range(seq_len - 1):
                if markers_list[t] == TEXT and markers_list[t + 1] == TEXT:
                    labels[0, t] = ids[0, t + 1]
            if self.smooth_pixels:
                n_patches = rows * cols
                patch_dim = 3 * patch_size * patch_size
                p_idx = torch.arange(n_patches, dtype=torch.float32).unsqueeze(1)
                d_idx = torch.arange(patch_dim, dtype=torch.float32).unsqueeze(0)
                phase = torch.randn(1, patch_dim, generator=g) * 0.05
                wave = torch.sin(p_idx * 0.7 + d_idx * 0.013 + phase) + 0.5 * torch.cos(
                    p_idx * 0.3 - d_idx * 0.007
                )
                pixel_values = (wave * self.pixel_std).reshape(n_patches, 3, patch_size, patch_size).to(
                    device=device, dtype=dtype
                )
            else:
                pixel_values = (torch.randn(rows * cols, 3, patch_size, patch_size, generator=g) * self.pixel_std).to(
                    device=device, dtype=dtype
                )
            # 适配 Wave S2-2：SequenceContext.image_grid_thw 留在 CPU，AutoModel image_grid_hws 迁至目标设备。
            grid = torch.tensor([[1, rows, cols]], dtype=torch.long, device="cpu")
            pos = torch.arange(seq_len, device=device).unsqueeze(0)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(device))
            ctx.position_ids = cast(torch.LongTensor, pos)
            ctx.image_grid_thw = grid
            ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
            ctx.mm_token_type_ids = cast(torch.LongTensor, mm_types)
            ctx.extras["v41_image_markers"] = V41ImageMarkersExtra(markers=markers)
            lc = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
            move_loss_ctx_to_device(lc, device)
            setattr(ctx, "_f3_labels", labels)
            setattr(ctx, "_f3_pv_template", pixel_values)
            setattr(
                ctx,
                "_f3_hf_kwargs",
                {
                    "input_ids": ids,
                    "position_ids": pos,
                    "attention_mask": torch.ones_like(ids),
                    "image_grid_hws": grid[:, 1:].to(device).contiguous(),
                    "vision_token_types": markers,
                },
            )
            return ctx, lc

        return [make_row(seed, rows, cols) for seed, rows, cols in self.twin_specs]

    def build_internal_sample(
        self,
        *,
        model: BaseModel,
        device: torch.device,
        dtype: torch.dtype,
        vocab_size: int | None,
        seq_len: int,
    ) -> tuple[SequenceContext, Any]:
        mcfg = model.config
        tcfg = getattr(mcfg, "text_config", None) or mcfg
        vocab = int(vocab_size) if vocab_size is not None else int(getattr(tcfg, "vocab_size", 32000))
        image_token_id = int(getattr(mcfg, "image_token_id", getattr(tcfg, "image_token_id", vocab - 1)))
        lo = 8
        hi = max(lo + 2, min(vocab - 8, image_token_id))
        if hi <= lo:
            lo, hi = 0, max(2, vocab)
        vc = getattr(mcfg, "vision_config", None)
        patch = int(getattr(vc, "patch_size", 14))
        proj_cfg = getattr(mcfg, "projector_config", None)
        downsample_ratio = max(1, int(getattr(proj_cfg, "downsample_ratio", 3)))
        rows, cols = self.rows, self.cols
        span_ids, span_markers = image_span(-(-rows // downsample_ratio), -(-cols // downsample_ratio), image_token_id)
        text_before = 4
        text_after = max(4, seq_len - text_before - len(span_ids))
        ids_list = (
            torch.randint(lo, hi, (text_before,)).tolist()
            + span_ids
            + torch.randint(lo, hi, (text_after,)).tolist()
        )
        markers_list = [TEXT] * text_before + span_markers + [TEXT] * text_after
        text_len = len(ids_list)
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        markers = torch.tensor([markers_list], dtype=torch.long, device=device)
        mm_types = torch.full((1, text_len), int(ModalityId.TEXT), dtype=torch.long, device=device)
        mm_types[markers != TEXT] = int(ModalityId.IMAGE)
        labels = torch.full((1, text_len), IGNORE_INDEX, dtype=torch.long, device=device)
        for t in range(text_len - 1):
            if markers_list[t] == TEXT and markers_list[t + 1] == TEXT:
                labels[0, t] = ids[0, t + 1]
        pixel_values = (torch.randn(rows * cols, 3, patch, patch) * self.pixel_std).to(device=device, dtype=dtype)
        ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(device))
        ctx.position_ids = cast(torch.LongTensor, torch.arange(text_len, device=device).unsqueeze(0))
        ctx.image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long, device="cpu")
        ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
        ctx.mm_token_type_ids = cast(torch.LongTensor, mm_types)
        ctx.extras["v41_image_markers"] = V41ImageMarkersExtra(markers=markers)
        lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
        move_loss_ctx_to_device(lc, device)
        return ctx, lc


def make_dsv41_text_twin_builders(
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    m2_dtype: torch.dtype = torch.float32,
    m2_device: str | torch.device | None = None,
    num_layers: int = 4,
    source_layer_ids: Sequence[int] | None = None,
    num_experts: int = 16,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """DeepSeek-V4.1 text reduced twin: XT ``DeepseekV41Config`` vs AutoModel ``DeepseekV41ForCausalLM`` from disk."""
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    m2_dev = torch.device(m2_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    reduced_cache: dict[str, Path] = {}

    def m2_cfg_mutator(cfg: Any) -> None:
        configure_eager_backends(cfg)

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir),
                num_layers=num_layers,
                source_layer_ids=source_layer_ids,
                num_experts=num_experts,
                disable_engram=True,
                keep_vision=False,
                scale_dequantizer=_dequantize_v41_scale,
            )
        return reduced_cache[key]

    def text_backbone_cfg_mutator(cfg: Any) -> None:
        configure_eager_backends(cfg)
        tcfg = getattr(cfg, "text_config", cfg)
        tcfg.router = tcfg.router.model_copy(update={"vision_bias": True})

    def build_model_from_hf(hf_dir: Path, *, ep_size: int = 1) -> BaseModel:
        return load_xt_model_from_disk(
            reduced_dir(hf_dir),
            cfg_cls=DeepseekV41Config,
            device=dev,
            dtype=dtype,
            cfg_mutator=text_backbone_cfg_mutator,
            strict=True,
            ep_size=ep_size,
        )

    def build_reduced_hf_twin(hf_dir: Path) -> tuple[Any, Any, Any]:
        if not os.environ.get("XTUNER_TEST_AUTOMODEL_DIR"):
            raise RuntimeError(
                "XTUNER_TEST_AUTOMODEL_DIR must point to a NeMo AutoModel source checkout for DeepSeek-V4.1 conformance"
            )
        reference = _load_automodel_without_shadowing_tests()
        from nemo_automodel.components.models.common import BackendConfig

        rdir = reduced_dir(hf_dir)
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = local_cuda_device() if use_m3 else m2_dev
        cur_dtype = dtype if use_m3 else m2_dtype
        xt_model = load_xt_model_from_disk(
            rdir,
            cfg_cls=DeepseekV41Config,
            device=cur_dev,
            dtype=cur_dtype,
            cfg_mutator=None if use_m3 else m2_cfg_mutator,
            strict=True,
        )
        raw_cfg = json.loads((rdir / "config.json").read_text())
        tc = raw_cfg["text_config"]
        backend = BackendConfig(
            attn="eager",
            linear="torch",
            rms_norm="torch_fp32",
            experts="torch" if cur_dtype == torch.float32 else "torch_mm",
            dispatcher="torch",
        )
        am_cfg = reference.config.DeepseekV41Config(
            vision_config=reference.config.DeepseekV41VisionConfig(num_hidden_layers=0),
            text_config=reference.config.DeepseekV41TextConfig(**tc),
            dtype="bfloat16" if cur_dtype == torch.bfloat16 else "float32",
        )
        theirs = reference.model.DeepseekV41ForCausalLM(am_cfg, backend=backend, tokenizer=None)
        theirs.to_empty(device=cur_dev)
        theirs.initialize_weights(cur_dev, dtype=cur_dtype)

        # AutoModel 侧从磁盘读取 safetensors 并经其 state_dict_adapter 独立映射加载。
        raw_sd = load_hf_safetensors_into_memory(rdir)
        native_sd = theirs.state_dict_adapter.from_hf(raw_sd)
        target_keys = set(theirs.state_dict().keys())
        filtered_sd = {k: v for k, v in native_sd.items() if k in target_keys}
        theirs.load_state_dict(filtered_sd, strict=True)
        theirs.eval()

        hidden_size = int(getattr(xt_model.config, "hidden_size"))
        vocab_size = int(getattr(xt_model.config, "vocab_size"))

        def make_samples() -> list[tuple[Any, Any]]:
            out: list[tuple[Any, Any]] = []
            for seed, seq_len in ((701, 18), (802, 14)):
                g = torch.Generator().manual_seed(seed)
                ids = torch.randint(8, vocab_size - 8, (1, seq_len), generator=g).to(cur_dev)
                labels = torch.randint(8, vocab_size - 8, (1, seq_len), generator=g).to(cur_dev)
                emb = (torch.randn(1, seq_len, hidden_size, generator=g) * 0.5).to(device=cur_dev, dtype=cur_dtype)
                pos = torch.arange(seq_len, device=cur_dev).unsqueeze(0)
                ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(cur_dev))
                ctx.inputs_embeds = cast(torch.FloatTensor, emb)
                ctx.position_ids = cast(torch.LongTensor, pos)
                lc = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
                move_loss_ctx_to_device(lc, cur_dev)
                setattr(ctx, "_f3_labels", labels)
                setattr(ctx, "_f3_pos", pos)
                out.append((ctx, lc))
            return out

        def hf_runner(sample_in: Any, sample_target: Any) -> dict[str, Any]:
            theirs.zero_grad(set_to_none=True)
            assert sample_in.inputs_embeds is not None
            emb = sample_in.inputs_embeds.detach().clone().requires_grad_(True)
            mask = torch.ones_like(sample_in.input_ids)
            backbone = theirs.model(
                input_ids=sample_in.input_ids,
                inputs_embeds=emb,
                position_ids=getattr(sample_in, "_f3_pos"),
                attention_mask=mask,
            )
            hidden = backbone.hidden_states if hasattr(backbone, "hidden_states") else backbone[0]
            logits = theirs.lm_head(hidden)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                getattr(sample_in, "_f3_labels").reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            loss.backward()
            return {
                "logits": logits.detach(),
                "loss": loss.detach(),
                "inputs_embeds": emb,
                "params": dict(theirs.named_parameters()),
            }

        return hf_runner, xt_model, make_samples

    return build_model_from_hf, build_reduced_hf_twin


def make_dsv41_vl_twin_builders(
    *,
    keep_vision: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    m2_dtype: torch.dtype = torch.float32,
    m2_device: str | torch.device | None = None,
    num_layers: int = 4,
    source_layer_ids: Sequence[int] | None = None,
    num_experts: int = 16,
    sample_builder: DeepSeekV41MediaSampleBuilder | None = None,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """DeepSeek-V4.1 full-VLM reduced twin: XT ``DeepseekV41BaseConfig`` vs AutoModel ``DeepseekV41ForCausalLM``.

    Builds the SigLIP-style vision tower (``vision_tower``), aligner (``multi_modal_projector``) and reduced
    MoE ``language_model`` with ``router.vision_bias=True`` from the verified on-disk checkpoint crop, and
    evaluates real multimodal samples (``pixel_values`` + image spans + ``V41ImageMarkersExtra``). The HF
    side returns ``"pixel_values": hf_pv`` so M2/M3 enforce non-zero ``pixel_values.grad``.
    """
    if not keep_vision:
        return make_dsv41_text_twin_builders(
            dtype=dtype,
            device=device,
            m2_dtype=m2_dtype,
            m2_device=m2_device,
            num_layers=num_layers,
            source_layer_ids=source_layer_ids,
            num_experts=num_experts,
        )

    builder = sample_builder or DeepSeekV41MediaSampleBuilder()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    m2_dev = torch.device(m2_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    reduced_cache: dict[str, Path] = {}

    def backbone_cfg_mutator(cfg: Any) -> None:
        configure_eager_backends(cfg)
        tcfg = getattr(cfg, "text_config", cfg)
        tcfg.router = tcfg.router.model_copy(update={"vision_bias": True})

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir),
                num_layers=num_layers,
                source_layer_ids=source_layer_ids,
                num_experts=num_experts,
                disable_engram=True,
                keep_vision=True,
                scale_dequantizer=_dequantize_v41_scale,
            )
        return reduced_cache[key]

    def build_model_from_hf(hf_dir: Path, *, ep_size: int = 1) -> BaseModel:
        return load_xt_model_from_disk(
            reduced_dir(hf_dir),
            cfg_cls=DeepseekV41BaseConfig,
            device=dev,
            dtype=dtype,
            cfg_mutator=backbone_cfg_mutator,
            strict=True,
            ep_size=ep_size,
        )

    def build_reduced_hf_twin(hf_dir: Path) -> tuple[Any, Any, Any]:
        if not os.environ.get("XTUNER_TEST_AUTOMODEL_DIR"):
            raise RuntimeError(
                "XTUNER_TEST_AUTOMODEL_DIR must point to a NeMo AutoModel source checkout for "
                "DeepSeek-V4.1 conformance"
            )
        reference = _load_automodel_without_shadowing_tests()
        from nemo_automodel.components.models.common import BackendConfig

        rdir = reduced_dir(hf_dir)
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = local_cuda_device() if use_m3 else m2_dev
        cur_dtype = dtype if use_m3 else m2_dtype
        xt_model = load_xt_model_from_disk(
            rdir,
            cfg_cls=DeepseekV41BaseConfig,
            device=cur_dev,
            dtype=cur_dtype,
            cfg_mutator=None if use_m3 else backbone_cfg_mutator,
            strict=True,
        )
        raw_cfg = json.loads((rdir / "config.json").read_text())
        tc = raw_cfg["text_config"]
        vc = {k: v for k, v in raw_cfg["vision_config"].items() if k != "model_type"}
        backend = BackendConfig(
            attn="eager",
            linear="torch",
            rms_norm="torch_fp32",
            experts="torch" if cur_dtype == torch.float32 else "torch_mm",
            dispatcher="torch",
        )
        am_cfg = reference.config.DeepseekV41Config(
            vision_config=reference.config.DeepseekV41VisionConfig(**vc),
            text_config=reference.config.DeepseekV41TextConfig(**tc),
            image_token_id=int(raw_cfg.get("image_token_id", 129264)),
            dtype="bfloat16" if cur_dtype == torch.bfloat16 else "float32",
        )
        theirs = reference.model.DeepseekV41ForCausalLM(am_cfg, backend=backend, tokenizer=None)
        theirs.to_empty(device=cur_dev)
        theirs.initialize_weights(cur_dev, dtype=cur_dtype)

        # AutoModel 侧从磁盘读取 safetensors 并经其 state_dict_adapter 独立映射加载。
        raw_sd = load_hf_safetensors_into_memory(rdir)
        native_sd = theirs.state_dict_adapter.from_hf(raw_sd)
        target_keys = set(theirs.state_dict().keys())
        filtered_sd = {k: v for k, v in native_sd.items() if k in target_keys}
        theirs.load_state_dict(filtered_sd, strict=True)
        theirs.eval()

        def make_samples() -> list[tuple[Any, Any]]:
            return builder.build_twin_samples(
                raw_cfg=raw_cfg,
                hf_model=theirs,
                xt_model=xt_model,
                device=cur_dev,
                dtype=cur_dtype,
            )

        def hf_runner(sample_in: Any, sample_target: Any) -> dict[str, Any]:
            theirs.zero_grad(set_to_none=True)
            hf_pv = getattr(sample_in, "_f3_pv_template").detach().clone().requires_grad_(True)
            kwargs = dict(getattr(sample_in, "_f3_hf_kwargs"))
            kwargs["pixel_values"] = hf_pv
            out = theirs(**kwargs)
            logits = out.logits
            labels = getattr(sample_in, "_f3_labels")
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            loss.backward()
            return {
                "logits": logits.detach(),
                "loss": loss.detach(),
                "pixel_values": hf_pv,
                "params": dict(theirs.named_parameters()),
            }

        return hf_runner, xt_model, make_samples

    return build_model_from_hf, build_reduced_hf_twin
