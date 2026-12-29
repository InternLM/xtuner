"""Shared tiny config factories, CPU shims and generic hooks for Tier 1 synthetic model suites.

Pure helper module (not collected by pytest) shared by ``test_synthetic_text_models.py`` and
``test_synthetic_vlm_models.py``.
"""

# mypy: disable-error-code="call-arg"
from __future__ import annotations

import contextlib
import copy
import os
import unittest
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn as nn
from packaging.version import Version

from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSpec,
)
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import Glm52MoEConfig
from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config
from xtuner.v1.model.glm52 import DSAMLAConfig
from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
from xtuner.v1.model.gpt_oss import GptOssConfig
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoEConfig
from xtuner.v1.model.qwen3_5.text_dense import Qwen3_5_VLTextDenseConfig
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoEConfig
from xtuner.v1.model.qwen3_5.text_moe_split import Qwen3_5_VLTextMoESplitConfig
from xtuner.v1.model.qwen3_vl.text_dense import Qwen3VLTextDense2BConfig
from xtuner.v1.model.qwen3_vl.text_moe import Qwen3VLTextMoE30BA3Config
from xtuner.v1.module.attention import GatedDeltaNetConfig, KDAConfig, MHAConfig, MLAConfig
from xtuner.v1.module.residual.mhc import MHCConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer import MoEFFN


_REPO_ROOT = Path(__file__).resolve().parents[2]
_HAS_CUDA = torch.cuda.is_available()
_MODEL_DEVICE = "cuda" if _HAS_CUDA else "cpu"


def _fla_gdn_bwd_blocked() -> bool:
    # FLA 在 SM90 + Triton [3.4.0, 3.7.1) 默认启用 TileLang 后端规避 #640；仅显式 FLA_TILELANG=0 回退 Triton 时才触发守卫
    if not _HAS_CUDA or torch.cuda.get_device_capability(0)[0] != 9:
        return False
    if os.environ.get("FLA_TILELANG") != "0":
        return False
    try:
        triton_ver = Version(version("triton"))
    except (PackageNotFoundError, ImportError, ValueError):
        return False
    return Version("3.4.0") <= triton_ver < Version("3.7.1")


# ---------------------------------------------------------------------------
# Module-scoped CPU compatibility for missing PyTorch CPU ops (CUDA paths untouched)
# ---------------------------------------------------------------------------


_orig_histc = torch.histc
_orig_repeat_interleave = torch.Tensor.repeat_interleave


def _cpu_safe_histc(input: torch.Tensor, bins: int, min: float, max: float) -> torch.Tensor:
    if input.device.type == "cpu" and input.dtype == torch.int64:
        return _orig_histc(input.float(), bins=bins, min=min, max=max)
    return _orig_histc(input, bins=bins, min=min, max=max)


def _align_loss_ctx(lc: Any, dev: torch.device) -> Any:
    if isinstance(lc, dict):
        for v in lc.values():
            _align_loss_ctx(v, dev)
        return lc
    kw = getattr(lc, "loss_kwargs", None)
    if kw is not None:
        for k, v in list(vars(kw).items()):
            if isinstance(v, torch.Tensor):
                setattr(kw, k, v.to(dev))
    return lc


def _is_fla_guard_error(exc: RuntimeError) -> bool:
    msg = str(exc)
    return "chunk_bwd_dqkwg" in msg or "(see #640)" in msg


def _cpu_safe_repeat_interleave(
    self: torch.Tensor,
    repeats: torch.Tensor | int | None = None,
    dim: int | None = None,
    output_size: int | None = None,
) -> torch.Tensor:
    if isinstance(repeats, torch.Tensor) and self.device.type == "cpu" and repeats.dtype.is_floating_point:
        repeats = repeats.long()
    return cast(Any, _orig_repeat_interleave)(self, repeats=repeats, dim=dim, output_size=output_size)


@contextlib.contextmanager
def _cpu_kernel_shims():
    # torch.histc(Long) 与浮点 repeats 的 Tensor.repeat_interleave 在 CPU 未实现，仅在 CPU 张量上补齐等价语义
    with patch("torch.histc", _cpu_safe_histc), patch("torch.Tensor.repeat_interleave", _cpu_safe_repeat_interleave):
        yield


@contextlib.contextmanager
def _save_hf_compat():
    if torch.cuda.is_available():
        yield
    else:
        with patch.multiple(
            torch.cpu,
            create=True,
            empty_cache=lambda *a, **k: None,
            reset_peak_memory_stats=lambda *a, **k: None,
            max_memory_allocated=lambda *a, **k: 0,
        ):
            yield


# ---------------------------------------------------------------------------
# Tiny config factories & sample builders (pure config capture -> cloudpickle-safe)
# ---------------------------------------------------------------------------


def _mha(**overrides: Any) -> MHAConfig:
    kwargs: dict[str, Any] = dict(
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        qk_norm=False,
        attn_impl="flash_attention" if _HAS_CUDA else "eager_attention",
    )
    kwargs.update(overrides)
    return MHAConfig(**kwargs)


def _greedy() -> GreedyRouterConfig:
    return GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0)


def _noaux(scale: float = 1.0) -> NoAuxRouterConfig:
    return NoAuxRouterConfig(
        n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=scale
    )


def _gdn() -> GatedDeltaNetConfig:
    return GatedDeltaNetConfig(
        num_value_heads=4,
        num_key_heads=4,
        key_head_dim=16,
        value_head_dim=16,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )


def _q35_rope() -> RopeParametersConfig:
    return RopeParametersConfig(
        rope_theta=10000000.0, rope_type="mrope_interleaved", mrope_section=[2, 2, 2], partial_rotary_factor=0.5
    )


def _fill_deterministic(model: Any) -> Any:
    with torch.no_grad():
        for idx, p in enumerate(model.parameters()):
            if p.is_floating_point():
                pos = torch.arange(p.numel(), dtype=torch.float32, device=p.device).reshape(p.shape)
                p.copy_(torch.sin(pos * 0.137 + (idx + 1) * 0.31) * 0.05)
        # NoAuxRouter 的 e_score_correction_bias 等缓冲由 torch.empty 分配，确定性填充避免未初始化堆内存含 NaN
        for b_idx, (name, buf) in enumerate(model.named_buffers()):
            if buf.is_floating_point() and (name.endswith("e_score_correction_bias") or not torch.isfinite(buf).all()):
                pos = torch.arange(buf.numel(), dtype=torch.float32, device=buf.device).reshape(buf.shape)
                buf.copy_((torch.sin(pos * 0.073 + (b_idx + 1) * 0.41) * 0.02).to(dtype=buf.dtype))
    return model


def _q2_cfg() -> Qwen2DenseConfig:
    return Qwen2DenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        max_window_layers=2,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(qkv_bias=True, head_dim=8),
        tie_word_embeddings=False,
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q3_cfg() -> Qwen3DenseConfig:
    return Qwen3DenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        max_window_layers=2,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(qk_norm=True, head_dim=8),
        tie_word_embeddings=False,
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q3moe_cfg() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(qk_norm=True, head_dim=8),
        router=_greedy(),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _dsv3_cfg() -> DeepSeekV3Config:
    return DeepSeekV3Config(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MLAConfig(
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            head_dim=16,
            num_attention_heads=4,
        ),
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0, rope_type="default"),
        router=_noaux(),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _gpt_oss_cfg() -> GptOssConfig:
    return GptOssConfig(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=256,
        intermediate_size=64,
        moe_intermediate_size=32,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        router=_greedy(),
        n_routed_experts=4,
        num_experts_per_tok=2,
        mlp_bias=False,
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            qkv_bias=True,
            o_bias=True,
            with_sink=True,
            sliding_window=16,
            attn_impl="flash_attention" if _HAS_CUDA else "eager_attention",
        ),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _gpt_oss_sp_cfg() -> GptOssConfig:
    cfg = _gpt_oss_cfg()
    return cfg.model_copy(update={"attention": cfg.attention.model_copy(update={"attn_impl": "flash_attention"})})


def _q3vl_dense_cfg() -> Qwen3VLTextDense2BConfig:
    return Qwen3VLTextDense2BConfig(
        vocab_size=64,
        max_position_embeddings=128,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        attention=_mha(head_dim=8),
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0, rope_type="default"),
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q3vl_moe_cfg() -> Qwen3VLTextMoE30BA3Config:
    return Qwen3VLTextMoE30BA3Config(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(head_dim=8),
        router=_greedy(),
        compile_cfg=False,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q35_dense_cfg() -> Qwen3_5_VLTextDenseConfig:
    return Qwen3_5_VLTextDenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(with_gate=True, head_dim=16),
        linear_attention=_gdn(),
        rope_parameters_cfg=_q35_rope(),
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q35_moe_kwargs() -> dict[str, Any]:
    return dict(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=_mha(with_gate=True, head_dim=16),
        linear_attention=_gdn(),
        router=_greedy(),
        rope_parameters_cfg=_q35_rope(),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _q35_moe_cfg() -> Qwen3_5_VLTextMoEConfig:
    return Qwen3_5_VLTextMoEConfig(**_q35_moe_kwargs(), mtp_config=None, moe_bias=True)


def _q35_split_cfg() -> Qwen3_5_VLTextMoESplitConfig:
    return Qwen3_5_VLTextMoESplitConfig(**_q35_moe_kwargs(), mtp_config=None, moe_bias=True)


def _glm52_cfg() -> Glm52MoEConfig:
    return Glm52MoEConfig(
        vocab_size=32,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1, 2],
        num_hidden_layers=3,
        first_k_dense_replace=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        attention=DSAMLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=4,
            q_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            index_topk=4,
            index_head_dim=16,
            index_n_heads=2,
            indexer_types=["full", "shared", "shared"],
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        hf_head_dim=4,
        qk_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        router=_noaux(2.5),
        mlp_layer_types=["dense", "sparse", "sparse"],
        num_nextn_predict_layers=1,
        compile_cfg=False,
        ep_size=1,
        dispatcher=None,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _glm53_text_cfg(vocab_size: int = 64) -> Glm53TextMoEConfig:
    return Glm53TextMoEConfig(
        vocab_size=vocab_size,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        attention=NoPEDSAMLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_rope_head_dim=0,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_topk=4,
            index_head_dim=16,
            index_n_heads=2,
            index_kpool=2,
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        linear_attention=KDAConfig(num_heads=2, head_dim=16, gate_lower_bound=-5.0),
        glm53_layer_types=["deepseek_sparse_attention"] * 4,
        mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
        router=_noaux(),
        mtp_config=None,
        dispatcher=None,
        ep_size=1,
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


_CFG_BY_KEY: dict[str, Callable[[], Any]] = {
    "qwen2": _q2_cfg,
    "qwen3": _q3_cfg,
    "qwen3_moe": _q3moe_cfg,
    "dsv3": _dsv3_cfg,
    "gpt_oss": _gpt_oss_cfg,
    "qwen3vl_dense": _q3vl_dense_cfg,
    "qwen3vl_moe": _q3vl_moe_cfg,
    "qwen3_5_dense": _q35_dense_cfg,
    "qwen3_5_moe": _q35_moe_cfg,
    "qwen3_5_split": _q35_split_cfg,
    "glm52": _glm52_cfg,
    "glm53_text": _glm53_text_cfg,
}


def _build_model_from_cfg_fn(cfg_fn: Callable[[], Any], with_stream_patch: bool = False) -> Any:
    cfg = cfg_fn()
    with patch("torch.cuda.Stream") if with_stream_patch else contextlib.nullcontext():
        torch.manual_seed(2026)
        model = cfg.build()
    model = _fill_deterministic(model)
    if _HAS_CUDA:
        model = model.to(device="cuda", dtype=torch.bfloat16)
        # 持久化 rope/FP32 缓冲保持原精度（_to_device_dtype skip_buffers_dtype 等价语义由 from_hf/M1 另验）
    return model


def _make_text_builder(key: str, with_stream_patch: bool = False) -> Callable[[], Any]:
    cfg_fn = _CFG_BY_KEY[key]

    def build() -> Any:
        return _build_model_from_cfg_fn(cfg_fn, with_stream_patch=with_stream_patch)

    return build


def _text_sample(vocab: int = 64) -> Callable[[Any], tuple[SequenceContext, Any]]:
    def make(model: Any) -> tuple[Any, Any]:
        dev = next(model.parameters()).device
        ids: Any = torch.randint(2, vocab - 1, (1, 10), dtype=torch.long).to(dev)
        ctx: Any = SequenceContext.from_input_ids((cast("torch.LongTensor", ids.cpu()),), device="cpu").to(dev)
        ctx.position_ids = torch.arange(10, device=dev).unsqueeze(0)
        labels = torch.randint(2, vocab - 1, (1, 10), dtype=torch.long).to(dev)
        lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
        return ctx, _align_loss_ctx(lc, dev)

    return make


def _scalar_loss(out: Any) -> torch.Tensor:
    loss = out.get("loss") if isinstance(out, dict) else getattr(out, "loss", None)
    if loss is None:
        loss = out["loss"]
    assert isinstance(loss, torch.Tensor), f"Model forward output lacks loss: {type(out)}"
    return loss


def _build_model_for_spec(spec: SyntheticModelConformanceSpec, seed: int) -> Any:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = spec.build_tiny_config()
    if spec.device is not None:
        model = model.to(spec.device)
    return model


def _sample_pair(spec: SyntheticModelConformanceSpec, model: nn.Module, seed: int) -> tuple[Any, Any]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        s, l = spec.build_sample_inputs(model)
    return s, l


def _make_compile_check(
    cuda_only: bool, full_default_cfg_on_gpu: bool = False
) -> Callable[[SyntheticModelConformanceSpec], None]:
    def check(spec: SyntheticModelConformanceSpec) -> None:
        if cuda_only and not _HAS_CUDA:
            raise unittest.SkipTest(f"{spec.name}: CUDA-only kernel forward is not supported on CPU")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_e: Any = _build_model_for_spec(spec, spec.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_c: Any = _build_model_for_spec(spec, spec.seed)
        model_c.load_state_dict(copy.deepcopy(model_e.state_dict()))

        default_compile_cfg = getattr(model_c, "default_compile_cfg", None)
        if full_default_cfg_on_gpu and _HAS_CUDA and default_compile_cfg:
            model_c._maybe_enable_compile(dict(default_compile_cfg))
        else:
            layers = getattr(model_c, "layers", None) or getattr(model_c.language_model, "layers")
            for layer in layers.values():
                is_moe_layer = isinstance(getattr(layer, "mlp", None), MoEFFN)
                layer._after_mlp = torch.compile(layer._after_mlp, fullgraph=not is_moe_layer, dynamic=False)
                attn_cls = type(getattr(layer, "self_attn", None)).__name__
                if attn_cls == "MultiHeadAttention" and not is_moe_layer:
                    layer._before_mlp = torch.compile(layer._before_mlp, fullgraph=True, dynamic=False)

        seq_e, loss_e = _sample_pair(spec, model_e, spec.seed + 7)
        seq_c, loss_c = _sample_pair(spec, model_c, spec.seed + 7)
        try:
            out_e = spec.forward_fn(model_e, seq_e, loss_e) if spec.forward_fn else model_e(seq_e, loss_e)
            out_c = spec.forward_fn(model_c, seq_c, loss_c) if spec.forward_fn else model_c(seq_c, loss_c)
            le, lc = _scalar_loss(out_e), _scalar_loss(out_c)
            le.backward()
            lc.backward()
        except RuntimeError as exc:
            if _is_fla_guard_error(exc):
                raise unittest.SkipTest(
                    f"{spec.name}: external FLA guard on this Triton version: {str(exc)[:120]}"
                ) from exc
            raise
        torch.testing.assert_close(lc, le, rtol=spec.compile_rtol or spec.rtol, atol=spec.compile_atol or spec.atol)
        compared = 0
        for name, pe in model_e.named_parameters():
            if not pe.requires_grad:
                continue
            pc = dict(model_c.named_parameters())[name]
            if pe.grad is None and pc.grad is None:
                continue
            assert pe.grad is not None and pc.grad is not None, f"compile grad None mismatch on {name}"
            torch.testing.assert_close(
                pc.grad.float(),
                pe.grad.float(),
                rtol=max(spec.rtol, 3e-2) if _HAS_CUDA else 1e-3,
                atol=max(spec.atol, 3e-2) if _HAS_CUDA else 1e-4,
            )
            compared += 1
        assert compared > 0

    return check


def _export_ep_hf(cfg: Any, root: Path) -> Path:
    model: Any = _fill_deterministic(cfg.build())
    model.set_hf(root / "src_meta")
    (root / "src_meta").mkdir(parents=True, exist_ok=True)
    hf_dir = root / "hf_ckpt"
    with _save_hf_compat():
        model.save_hf(hf_dir, save_dtype=torch.bfloat16)
    return hf_dir


def timedelta_s(seconds: int):
    from datetime import timedelta

    return timedelta(seconds=seconds)


def _forward_fn(m: nn.Module, s: Any, l: Any) -> Any:
    return m(s, l)
