"""Shared Test-ACL helpers for strict mounted-disk F3 ``tests/model/<family>/test_conformance.py`` slices.

Kept in ``tests/model/`` (never in read-only ``xtuner/_testing/model_conformance.py``) so all HF-specific
shard cropping, FP8/FP4 dequantization, and multimodal sample translation stay in the per-family Test ACL zone.

How independent two-sided disk loading works here:
  1. ``materialize_reduced_hf_checkpoint(hf_dir, ...)`` verifies the mounted checkpoint via
     ``verify_hf_checkpoint_dir`` and extracts ONLY the needed tensors from the mounted safetensors shards
     (``safe_open`` lazy per-key reads — never loading multi-hundred-GB full models into memory) into a cached
     plain-BF16 on-disk HF checkpoint ``reduced_dir`` (``config.json`` + ``model.safetensors`` or shards), then
     verifies ``reduced_dir`` with ``verify_hf_checkpoint_dir`` as well. FP8/FP4 weights are dequantized to
     plain BF16 and stale ``quantization_config`` is removed so HF and XTuner load identical values.
  2. On every twin build, HF reference calls ``hf_cls.from_pretrained(reduced_dir)`` and XTuner calls
     ``cfg_cls.from_hf(reduced_dir).build()`` + ``model.from_hf(reduced_dir)`` separately from ``reduced_dir``
     on disk — neither side ever receives an in-memory state dict from the other side.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import AutoModelForCausalLM
from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
from xtuner._testing.model_conformance import verify_hf_checkpoint_dir
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model_core.base import BaseModel
from xtuner.v1.model_core.fsdp_topology import materialize_meta_preserving_ties
from xtuner.v1.utils import IGNORE_INDEX


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")
_SHARD_TARGET_BYTES = 2 * 2**30
_SINGLE_FILE_MAX_BYTES = 4 * 2**30


def _local_cuda_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _is_vision_key(key: str) -> bool:
    return key.startswith(("vision.", "vision_tower.", "visual.", "vision_model.")) or any(
        tag in key for tag in (".vision_tower.", ".visual.", ".vision_model.")
    )


def materialize_reduced_hf_checkpoint(
    hf_dir: Path,
    *,
    num_layers: int = 4,
    num_experts: int | None = None,
    disable_engram: bool = True,
    keep_vision: bool = True,
    extra_text_config: dict[str, Any] | None = None,
) -> Path:
    """Extract a verified plain-BF16 reduced HF checkpoint onto local disk from a mounted HF checkpoint."""
    hf_dir = verify_hf_checkpoint_dir(Path(hf_dir))
    raw_cfg_bytes = (hf_dir / "config.json").read_bytes()
    cache_key = hashlib.sha256(
        raw_cfg_bytes
        + json.dumps(
            {
                "src": str(hf_dir.resolve()),
                "mtime": (hf_dir / "config.json").stat().st_mtime_ns,
                "layers": num_layers,
                "experts": num_experts,
                "engram": disable_engram,
                "vision": keep_vision,
                "extra": extra_text_config or {},
                "v": 5,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    model_type = str(json.loads(raw_cfg_bytes).get("model_type", "model")).replace("/", "_")
    cache_root = Path(os.environ.get("XTUNER_F3_CROP_CACHE", "/tmp/xtuner_f3_mounted_crops"))
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / f"{model_type}-{cache_key}"
    if (target / ".complete").is_file():
        try:
            return verify_hf_checkpoint_dir(target)
        except (FileNotFoundError, ValueError):
            pass

    tmp_target = Path(tempfile.mkdtemp(prefix=f".{cache_key}.tmp-", dir=str(cache_root)))
    try:
        cfg = json.loads(raw_cfg_bytes)
        text_cfg = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg
        orig_layers = int(text_cfg["num_hidden_layers"])
        n_layers = max(1, min(int(num_layers), orig_layers))
        text_cfg["num_hidden_layers"] = n_layers
        if "first_k_dense_replace" in text_cfg:
            text_cfg["first_k_dense_replace"] = min(int(text_cfg["first_k_dense_replace"]), n_layers)
        for field in ("layer_types", "mlp_layer_types", "indexer_types", "compress_ratios"):
            if isinstance(text_cfg.get(field), list):
                text_cfg[field] = text_cfg[field][:n_layers]
        if isinstance(text_cfg.get("linear_attn_config"), dict) and isinstance(text_cfg.get("layer_types"), list):
            lat = text_cfg["linear_attn_config"]
            lt = text_cfg["layer_types"]
            if "kda_layers" in lat:
                lat["kda_layers"] = [i for i, t in enumerate(lt) if t == "linear_attention"]
            if "full_attn_layers" in lat:
                lat["full_attn_layers"] = [i for i, t in enumerate(lt) if t != "linear_attention"]
        if "num_nextn_predict_layers" in text_cfg:
            text_cfg["num_nextn_predict_layers"] = 0

        # DeepSeek-V4.1 等跨层引用调度字段：只保留指向保留层的主源，关闭 DSpark 与超大 Engram 表。
        for field in ("kv_source_layer_ids", "index_source_layer_ids"):
            if isinstance(text_cfg.get(field), list):
                text_cfg[field] = [i for i in text_cfg[field] if i < n_layers]
        if int(text_cfg.get("candidate_source_layer_id", -1)) >= n_layers:
            text_cfg["candidate_source_layer_id"] = -1
        for field in list(text_cfg):
            if field.startswith("dspark_"):
                del text_cfg[field]
        if disable_engram and "engram_layer_ids" in text_cfg:
            text_cfg["engram_layer_ids"] = []
            if "engram_num_embeddings" in text_cfg:
                text_cfg["engram_num_embeddings"] = []

        new_num_experts: int | None = None
        orig_num_experts = 0
        exp_field = (
            "n_routed_experts"
            if "n_routed_experts" in text_cfg
            else ("num_experts" if "num_experts" in text_cfg else None)
        )
        if num_experts is not None and exp_field is not None:
            orig_num_experts = int(text_cfg[exp_field])
            new_num_experts = max(1, min(int(num_experts), orig_num_experts))
            text_cfg[exp_field] = new_num_experts
            if "num_experts_per_tok" in text_cfg:
                text_cfg["num_experts_per_tok"] = min(int(text_cfg["num_experts_per_tok"]), new_num_experts)
            if "n_group" in text_cfg:
                text_cfg["n_group"] = 1
            if "topk_group" in text_cfg:
                text_cfg["topk_group"] = 1
        if extra_text_config:
            text_cfg.update(extra_text_config)

        quant_cfg = cfg.pop("quantization_config", None) or {}
        if isinstance(text_cfg, dict):
            text_cfg.pop("quantization_config", None)
        for k in ("dtype", "torch_dtype"):
            if k in cfg:
                cfg[k] = "bfloat16"
            if k in text_cfg:
                text_cfg[k] = "bfloat16"

        index_path = hf_dir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        else:
            with safe_open(str(hf_dir / "model.safetensors"), framework="pt") as single_h:
                single_keys = list(single_h.keys())
            weight_map = {k: "model.safetensors" for k in single_keys}
        all_keys = set(weight_map)

        block_size = quant_cfg.get("weight_block_size", [128, 128])
        if isinstance(block_size, list):
            b0, b1 = int(block_size[0]), int(block_size[1])
        else:
            b0 = b1 = int(block_size)

        selected_keys: list[str] = []
        for key in weight_map:
            if key.endswith("_scale_inv"):
                continue
            # F2 原则：仅当配对 base weight 存在时才认定 .scale 为量化伴生键，避免误伤普通参数名。
            if key.endswith(".scale") and (key.removesuffix(".scale") + ".weight") in all_keys:
                continue
            if not keep_vision and (
                _is_vision_key(key) or key.startswith(("aligner.", "image_start", "image_end", "image_newline"))
            ):
                continue
            if key.startswith("mtp.") or ".mtp." in key:
                continue
            if disable_engram and ".engram" in key:
                continue
            if not _is_vision_key(key):
                m = _LAYER_RE.search(key)
                if m is not None and int(m.group(1)) >= n_layers:
                    continue
            em = _EXPERT_RE.search(key)
            if em is not None and new_num_experts is not None and int(em.group(1)) >= new_num_experts:
                continue
            selected_keys.append(key)

        by_shard: dict[str, list[str]] = {}
        for key in selected_keys:
            by_shard.setdefault(weight_map[key], []).append(key)

        tensors: dict[str, torch.Tensor] = {}
        with ExitStack() as stack:
            handles: dict[str, Any] = {}

            def shard_handle(shard_name: str) -> Any:
                if shard_name not in handles:
                    handles[shard_name] = stack.enter_context(
                        safe_open(str(hf_dir / shard_name), framework="pt", device="cpu")
                    )
                return handles[shard_name]

            for shard_name, keys in by_shard.items():
                handle = shard_handle(shard_name)
                for key in keys:
                    t = handle.get_tensor(key)
                    if t.dtype == torch.float8_e4m3fn or (t.dtype == torch.int8 and not key.endswith(".scale")):
                        scale_key = (
                            key + "_scale_inv"
                            if key + "_scale_inv" in all_keys
                            else (
                                key.removesuffix(".weight") + ".scale"
                                if key.removesuffix(".weight") + ".scale" in all_keys
                                else None
                            )
                        )
                        if scale_key is not None:
                            scale = shard_handle(weight_map[scale_key]).get_tensor(scale_key)
                            if scale_key.endswith(".scale"):
                                from xtuner.v1.model.deepseek_v41.weight_dequant import dequantize_released_weight

                                t = dequantize_released_weight(t, scale, dtype=torch.bfloat16)
                            else:
                                sf = scale.float()
                                s_full = sf.repeat_interleave(b0, dim=0).repeat_interleave(b1, dim=1)[
                                    : t.shape[0], : t.shape[1]
                                ]
                                assert s_full.shape == t.shape, (
                                    f"Scale shape {s_full.shape} != weight {t.shape} for {key}"
                                )
                                t = (t.float() * s_full).to(torch.bfloat16)
                        else:
                            t = t.float().to(torch.bfloat16)
                    # 3D 融合专家张量（如 Qwen3.5 experts.gate_up_proj / experts.down_proj）按专家维切片。
                    if (
                        new_num_experts is not None
                        and orig_num_experts > new_num_experts
                        and t.ndim >= 3
                        and t.shape[0] == orig_num_experts
                        and ".experts." in key
                    ):
                        t = t[:new_num_experts].contiguous()
                    # 同步裁剪 router 权重/偏置与 e_score_correction_bias 的第 0 维（原专家数维度）。
                    if (
                        new_num_experts is not None
                        and orig_num_experts > new_num_experts
                        and t.ndim in (1, 2)
                        and t.shape[0] == orig_num_experts
                        and (".gate." in key or "router" in key or "e_score_correction_bias" in key)
                    ):
                        t = t[:new_num_experts].clone()
                    tensors[key] = t.contiguous()

        total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        if total_bytes <= _SINGLE_FILE_MAX_BYTES:
            save_file(tensors, str(tmp_target / "model.safetensors"), metadata={"format": "pt"})
        else:
            shards: list[dict[str, torch.Tensor]] = []
            cur: dict[str, torch.Tensor] = {}
            cur_bytes = 0
            for k, t in tensors.items():
                nbytes = t.numel() * t.element_size()
                if cur and cur_bytes + nbytes > _SHARD_TARGET_BYTES:
                    shards.append(cur)
                    cur, cur_bytes = {}, 0
                cur[k] = t
                cur_bytes += nbytes
            if cur:
                shards.append(cur)
            n_shards = len(shards)
            out_wm: dict[str, str] = {}
            for idx, shard_dict in enumerate(shards, start=1):
                fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                save_file(shard_dict, str(tmp_target / fname), metadata={"format": "pt"})
                for k in shard_dict:
                    out_wm[k] = fname
            (tmp_target / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": out_wm})
            )

        # 复制 tokenizer / processor / remote-code 小文件，保证 from_pretrained 与 trust_remote_code 自包含。
        for src in sorted(hf_dir.iterdir()):
            if not src.is_file():
                continue
            if src.suffix in (".safetensors", ".pdf") or src.name in ("config.json", "model.safetensors.index.json"):
                continue
            if src.stat().st_size > 64 * 2**20:
                continue
            shutil.copy2(src, tmp_target / src.name)

        # config.json 最后写入，再落 .complete 完成标记，保证缓存目录不会暴露半写入状态。
        (tmp_target / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        verify_hf_checkpoint_dir(tmp_target)
        (tmp_target / ".complete").write_text("ok", encoding="utf-8")
        try:
            os.rename(tmp_target, target)
        except OSError:
            if not target.exists():
                raise
            shutil.rmtree(tmp_target, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp_target, ignore_errors=True)
        raise

    return verify_hf_checkpoint_dir(target)


def _restore_declared_fp32_params(model: nn.Module) -> None:
    """Keep declared fp32 params at fp32 after ``_to_device_dtype`` so source fp32 weights load/save losslessly."""
    owners = [model]
    named_towers = getattr(model, "named_towers", None)
    if callable(named_towers):
        owners.extend(ts.module for ts in named_towers() if ts.module is not None and ts.module is not model)
    with torch.no_grad():
        for owner in owners:
            precision = getattr(owner, "precision", None)
            if precision is None:
                continue
            names = precision.param_names
            if not names:
                continue
            clean = getattr(owner, "_clean_param_name", lambda x: x)
            for name, param in owner.named_parameters():
                if clean(name) in names and param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)


def load_xt_model_from_disk(
    reduced_dir: Path,
    *,
    cfg_cls: type | None = None,
    config_loader: Callable[[Path], Any] | None = None,
    device: torch.device | str,
    dtype: torch.dtype,
    cfg_mutator: Callable[[Any], None] | None = None,
    strict: bool = True,
    expected_missing_keys: Iterable[str] = (),
    expected_unloaded_keys: Iterable[str] = (),
    ep_size: int = 1,
) -> BaseModel:
    """Build a fresh XTuner model from config on disk and load weights with ``strict=True`` + exact key checks.

    Both single-tower and compose models call public ``model.from_hf(reduced_dir, strict=strict, load_device=dev)``
    directly and consume its 3-tuple ``(loaded, unloaded, missing)``, asserting exact expected key sets; internal
    compose strict index bijection is enforced by ``ComposeCheckpointIO.from_hf`` itself.
    """
    cfg = config_loader(Path(reduced_dir)) if config_loader is not None else cfg_cls.from_hf(str(reduced_dir))  # type: ignore[union-attr]
    targets = [cfg]
    for sub in ("text_config", "vision_config", "projector_config"):
        part = getattr(cfg, sub, None)
        if part is not None:
            targets.append(part)
    for obj in targets:
        if hasattr(obj, "compile_cfg"):
            obj.compile_cfg = False
        # 外部 HF 对齐只比纯 LM 目标：关闭 MoE 负载均衡与 z-loss 辅助损失，避免额外梯度污染探针比较。
        if hasattr(obj, "balancing_loss_cfg"):
            obj.balancing_loss_cfg = None
        if hasattr(obj, "z_loss_cfg"):
            obj.z_loss_cfg = None
    if cfg_mutator is not None:
        cfg_mutator(cfg)
    if ep_size > 1:
        for obj in targets:
            if hasattr(obj, "ep_size"):
                setattr(obj, "ep_size", ep_size)

    dev = torch.device(device)
    # Build on meta (no giant random init) then let from_hf materialize on the target device.
    with torch.device("meta"), patch("torch.cuda.Stream"):
        model = cfg.build()
    materialize_meta_preserving_ties(model, dev)
    model = model._to_device_dtype(device=dev, dtype=dtype, skip_buffers_dtype=True)
    if dtype != torch.float32:
        _restore_declared_fp32_params(model)

    exp_missing = set(expected_missing_keys)
    exp_unloaded = set(expected_unloaded_keys)
    res = model.from_hf(str(reduced_dir), strict=strict, load_device=dev)
    assert isinstance(res, tuple) and len(res) == 3, f"Unexpected from_hf return type: {type(res)}"
    loaded_set, unloaded_set, missing_set = set(res[0]), set(res[1]), set(res[2])
    assert len(loaded_set) > 0, f"from_hf loaded 0 tensors from {reduced_dir}"
    assert unloaded_set == exp_unloaded, (
        f"{reduced_dir}: unexpected unloaded model keys {sorted(unloaded_set - exp_unloaded)[:10]} "
        f"(expected-but-present {sorted(exp_unloaded - unloaded_set)[:10]})"
    )
    assert missing_set == exp_missing, (
        f"{reduced_dir}: unexpected missing HF keys {sorted(missing_set - exp_missing)[:10]} "
        f"(expected-but-present {sorted(exp_missing - missing_set)[:10]})"
    )
    model.eval()
    return model


def _filter_call_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    # 仅下发 forward 显式声明的参数，避免 **kwargs 把模型不认识的键透传到子模块。
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def _move_loss_ctx_to_device(lc: Any, device: torch.device) -> Any:
    if isinstance(lc, dict):
        for v in lc.values():
            _move_loss_ctx_to_device(v, device)
        return lc
    kw = getattr(lc, "loss_kwargs", None)
    if kw is not None:
        for k, v in list(vars(kw).items()):
            if isinstance(v, torch.Tensor):
                setattr(kw, k, v.to(device))
        w = getattr(kw, "loss_weight", None)
        if isinstance(w, torch.Tensor):
            kw.loss_weight = w / w.sum().clamp_min(1.0)
    return lc


def _restore_source_fp32_params(model: nn.Module, hf_dir: Path) -> None:
    """Restore checkpoint-FP32 tensors whose modules XTuner's precision policy pins to FP32.

    ``from_pretrained(dtype=bf16)`` downcasts every parameter unless HF declares a keep-in-fp32 module.
    The checkpoint's small FP32 params (e.g. decay gates, norm scales, mHC base/scale) are intentionally
    kept FP32 by XTuner, so a BF16 M3 twin must restore their exact source values to match precision policy.
    """
    tensors: dict[str, torch.Tensor] = dict(model.named_parameters())
    tensors.update(dict(model.named_buffers()))
    if not tensors:
        return
    alias_map = (
        (".hc_attn_base", ".attn_hc.base"),
        (".hc_attn_scale", ".attn_hc.scale"),
        (".hc_ffn_base", ".ffn_hc.base"),
        (".hc_ffn_scale", ".ffn_hc.scale"),
        (".self_attn.A_log", ".self_attn.forget_gate.A_log"),
        (".self_attn.dt_bias", ".self_attn.forget_gate.dt_bias"),
    )

    def model_name_for(key: str) -> str:
        name = key
        for checkpoint_part, transformers_part in alias_map:
            if checkpoint_part in name:
                name = name.replace(checkpoint_part, transformers_part)
        return name

    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(hf_dir / "model.safetensors"), framework="pt", device="cpu") as handle:
            weight_map = {key: "model.safetensors" for key in handle.keys()}
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for key, shard in weight_map.items():
        model_name = model_name_for(key)
        if model_name in tensors:
            by_shard.setdefault(shard, []).append((key, model_name))
    for shard, pairs in by_shard.items():
        with safe_open(str(hf_dir / shard), framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for key, model_name in pairs:
                if key not in available:
                    continue
                if handle.get_slice(key).get_dtype() != "F32":
                    continue
                tensor = tensors[model_name]
                src = handle.get_tensor(key)
                if src.shape != tensor.shape:
                    continue
                tensor.data = src.to(device=tensor.device, dtype=torch.float32)


def load_hf_model_from_disk(
    reduced_dir: Path,
    *,
    hf_cls: type | None,
    device: torch.device | str,
    dtype: torch.dtype,
    trust_remote_code: bool = False,
    attn_implementation: str = "eager",
    restore_source_fp32: bool = False,
) -> nn.Module:
    cls: Any = hf_cls if hf_cls is not None else AutoModelForCausalLM
    model = cls.from_pretrained(
        str(reduced_dir),
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    ).to(device)
    if restore_source_fp32 and dtype == torch.bfloat16:
        _restore_source_fp32_params(model, reduced_dir)
    return model.eval()


def make_text_twin_builders(
    *,
    cfg_cls: type | None = None,
    config_loader: Callable[[Path], Any] | None = None,
    hf_cls: type | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    twin_dtype: torch.dtype = torch.float32,
    twin_device: str | torch.device | None = None,
    m3_twin_dtype: torch.dtype | None = None,
    num_layers: int = 4,
    num_experts: int | None = None,
    cfg_mutator: Callable[[Any], None] | None = None,
    strict: bool = True,
    hf_trust_remote_code: bool = False,
    hf_attn_impl: str = "eager",
    m3_hf_attn_impl: str = "",
    seq_lens: tuple[int, int] = (18, 14),
    keep_vision: bool = False,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """Create ``(build_model_from_hf, build_reduced_hf_twin)`` for text LLMs using ``inputs_embeds`` grad parity."""
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    twin_dev = torch.device(twin_device or "cpu")
    reduced_cache: dict[str, Path] = {}

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir), num_layers=num_layers, num_experts=num_experts, keep_vision=keep_vision
            )
        return reduced_cache[key]

    def build_model_from_hf(hf_dir: Path, *, ep_size: int = 1) -> BaseModel:
        return load_xt_model_from_disk(
            reduced_dir(hf_dir),
            cfg_cls=cfg_cls,
            config_loader=config_loader,
            device=dev,
            dtype=dtype,
            cfg_mutator=cfg_mutator,
            strict=strict,
            ep_size=ep_size,
        )

    def make_samples_for(
        xt_model: BaseModel, hidden_size: int, vocab_size: int, sdev: torch.device, sdt: torch.dtype
    ) -> Callable[[], list[tuple[Any, Any]]]:
        def make_samples() -> list[tuple[Any, Any]]:
            out: list[tuple[Any, Any]] = []
            for seed, seq_len in ((101, seq_lens[0]), (202, seq_lens[1])):
                g = torch.Generator().manual_seed(seed)
                ids = torch.randint(8, vocab_size - 8, (1, seq_len), generator=g).to(sdev)
                labels = torch.randint(8, vocab_size - 8, (1, seq_len), generator=g).to(sdev)
                emb = (torch.randn(1, seq_len, hidden_size, generator=g) * 0.5).to(device=sdev, dtype=sdt)
                pos = torch.arange(seq_len, device=sdev).unsqueeze(0)
                ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(sdev))
                ctx.inputs_embeds = cast(torch.FloatTensor, emb)
                ctx.position_ids = cast(torch.LongTensor, pos)
                lc_batch = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)
                lc = lc_batch[0]
                _move_loss_ctx_to_device(lc, sdev)
                setattr(ctx, "_f3_labels", labels)
                setattr(ctx, "_f3_pos", pos)
                out.append((ctx, lc))
            return out

        return make_samples

    def build_reduced_hf_twin(hf_dir: Path) -> tuple[Any, Any, Any]:
        rdir = reduced_dir(hf_dir)
        # 双侧各自独立从磁盘分片加载；M2 默认 CPU FP32 锁 1e-5；M3 走当前 rank GPU BF16 生产内核（不套 cfg_mutator）。
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = _local_cuda_device() if use_m3 else twin_dev
        cur_dtype = (m3_twin_dtype if m3_twin_dtype is not None else dtype) if use_m3 else twin_dtype
        xt_model = load_xt_model_from_disk(
            rdir,
            cfg_cls=cfg_cls,
            config_loader=config_loader,
            device=cur_dev,
            dtype=cur_dtype,
            cfg_mutator=None if use_m3 else cfg_mutator,
            strict=strict,
        )
        hf_model = load_hf_model_from_disk(
            rdir,
            hf_cls=hf_cls,
            device=cur_dev,
            dtype=cur_dtype,
            trust_remote_code=hf_trust_remote_code,
            attn_implementation=(m3_hf_attn_impl or hf_attn_impl) if use_m3 else hf_attn_impl,
            restore_source_fp32=use_m3,
        )
        tc_cfg: Any = getattr(xt_model.config, "text_config", None) or xt_model.config
        hidden_size = int(getattr(tc_cfg, "hidden_size"))
        vocab_size = int(getattr(tc_cfg, "vocab_size"))

        def hf_runner(sample_in: Any, sample_target: Any) -> dict[str, Any]:
            hf_model.zero_grad(set_to_none=True)
            assert sample_in.inputs_embeds is not None
            emb = sample_in.inputs_embeds.detach().clone().requires_grad_(True)
            kwargs = _filter_call_kwargs(
                hf_model.forward,
                {
                    "inputs_embeds": emb,
                    "position_ids": getattr(sample_in, "_f3_pos"),
                    "attention_mask": torch.ones_like(sample_in.input_ids),
                    "use_cache": False,
                },
            )
            with _cpu_kernel_shims():
                out = hf_model(**kwargs)
            logits = out.logits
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
                "params": dict(hf_model.named_parameters()),
            }

        return hf_runner, xt_model, make_samples_for(xt_model, hidden_size, vocab_size, cur_dev, cur_dtype)

    return build_model_from_hf, build_reduced_hf_twin


def make_vlm_twin_builders(
    *,
    cfg_cls: type | None = None,
    config_loader: Callable[[Path], Any] | None = None,
    hf_cls: type | None = None,
    vision_kind: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    twin_dtype: torch.dtype | None = torch.float32,
    twin_device: str | torch.device | None = "cpu",
    m3_twin_dtype: torch.dtype | None = None,
    num_layers: int = 4,
    num_experts: int | None = None,
    cfg_mutator: Callable[[Any], None] | None = None,
    strict: bool = True,
    hf_trust_remote_code: bool = False,
    hf_attn_impl: str = "eager",
    m3_hf_attn_impl: str = "",
    pixel_std: float = 0.4,
    smooth_pixels: bool = False,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """Create ``(build_model_from_hf, build_reduced_hf_twin)`` for VLMs with real ``pixel_values`` media grads.

    ``vision_kind``:
      - ``"qwen"``: Qwen3-VL / Qwen3.5 (2D patch ``pixel_values`` + ``image_grid_thw`` + mRoPE position_ids).
      - ``"glm53"``: GLM-5.3 (2D patch ``pixel_values`` + ``image_grid_thw`` + explicit ``mm_token_type_ids``).
      - ``"intern"``: InternS1 / InternVL (4D image ``pixel_values`` + ``image_token_id`` placeholder span).
    """
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    # M2 默认 CPU FP32 对照原生 HF（与文本套件一致）；M3 走 spawn rank 自身 GPU BF16 生产内核。
    twin_dev = torch.device(twin_device or "cpu")
    twin_dtype = twin_dtype or torch.float32
    reduced_cache: dict[str, Path] = {}

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir), num_layers=num_layers, num_experts=num_experts, keep_vision=True
            )
        return reduced_cache[key]

    def build_model_from_hf(hf_dir: Path, *, ep_size: int = 1) -> BaseModel:
        return load_xt_model_from_disk(
            reduced_dir(hf_dir),
            cfg_cls=cfg_cls,
            config_loader=config_loader,
            device=dev,
            dtype=dtype,
            cfg_mutator=cfg_mutator,
            strict=strict,
            ep_size=ep_size,
        )

    def build_reduced_hf_twin(hf_dir: Path) -> tuple[Any, Any, Any]:
        rdir = reduced_dir(hf_dir)
        raw_cfg = json.loads((rdir / "config.json").read_text())
        vc = raw_cfg["vision_config"]
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = _local_cuda_device() if use_m3 else twin_dev
        cur_dtype = (m3_twin_dtype if m3_twin_dtype is not None else dtype) if use_m3 else twin_dtype
        xt_model = load_xt_model_from_disk(
            rdir,
            cfg_cls=cfg_cls,
            config_loader=config_loader,
            device=cur_dev,
            dtype=cur_dtype,
            cfg_mutator=None if use_m3 else cfg_mutator,
            strict=strict,
        )
        hf_model = load_hf_model_from_disk(
            rdir,
            hf_cls=hf_cls,
            device=cur_dev,
            dtype=cur_dtype,
            trust_remote_code=hf_trust_remote_code,
            attn_implementation=(m3_hf_attn_impl or hf_attn_impl) if use_m3 else hf_attn_impl,
            restore_source_fp32=use_m3,
        )

        image_token_id = int(raw_cfg["image_token_id"])
        vocab_size = int(raw_cfg["text_config"]["vocab_size"] if "text_config" in raw_cfg else raw_cfg["vocab_size"])

        # 预计算与图像网格绑定的确定性常量（与 seed 无关的几何量只算一次）。
        if vision_kind in ("qwen", "glm53"):
            merge = int(vc.get("spatial_merge_size", 2))
            patch = int(vc.get("patch_size", 16))
            tps = int(vc.get("temporal_patch_size", 2))
            in_c = int(vc.get("in_channels", 3))
            patch_dim = in_c * tps * patch * patch
            grid_one = torch.tensor([[1, merge, merge]], dtype=torch.long, device=cur_dev)
            num_patches = int(merge * merge)
            num_img_tokens = 1
            pixel_shape: tuple[int, ...] = (num_patches, patch_dim)
        else:
            image_size_raw = vc.get("image_size", 448)
            img_side = int(image_size_raw[0] if isinstance(image_size_raw, list) else image_size_raw)
            in_c = int(vc.get("num_channels", 3))
            num_img_tokens = int(raw_cfg["image_seq_length"])
            pixel_shape = (1, in_c, img_side, img_side)

        def make_samples() -> list[tuple[Any, Any]]:
            out: list[tuple[Any, Any]] = []
            for seed in (301, 502):
                g = torch.Generator().manual_seed(seed)
                if smooth_pixels:
                    # 平滑低频空间块比 i.i.d. 白噪声更接近真实图像分布，避免视觉输出退化成尖刺向量放大 BF16 1-ULP 误差。
                    p_idx = torch.arange(pixel_shape[0], dtype=torch.float32).unsqueeze(1)
                    d_idx = torch.arange(pixel_shape[-1], dtype=torch.float32).unsqueeze(0)
                    phase = torch.randn(1, pixel_shape[-1], generator=g) * 0.05
                    wave = torch.sin(p_idx * 0.7 + d_idx * 0.013 + phase) + 0.5 * torch.cos(
                        p_idx * 0.3 - d_idx * 0.007
                    )
                    pv = (wave * pixel_std).to(device=cur_dev, dtype=cur_dtype)
                else:
                    pv = (torch.randn(*pixel_shape, generator=g) * pixel_std).to(device=cur_dev, dtype=cur_dtype)
                if vision_kind in ("qwen", "glm53"):
                    placeholder_idx = 5
                    text_len = placeholder_idx + num_img_tokens + 12
                    ids_full = torch.randint(8, vocab_size - 8, (1, text_len), generator=g).to(cur_dev)
                    ids_full[0, placeholder_idx] = image_token_id
                    pos_full = torch.arange(text_len, device=cur_dev).unsqueeze(0)
                    mm_full = torch.zeros((1, text_len), dtype=torch.long, device=cur_dev)
                    mm_full[0, placeholder_idx] = 1  # ModalityId.IMAGE
                    labels_full = torch.randint(8, vocab_size - 8, (1, text_len), generator=g).to(cur_dev)
                    labels = labels_full[:, 1:].contiguous()

                    ids_xt = ids_full[:, :-1].contiguous()
                    pos_xt = pos_full[:, :-1].contiguous()
                    if vision_kind == "qwen":
                        rope_fn = getattr(hf_model.model, "get_rope_index", None) or getattr(
                            hf_model, "get_rope_index", None
                        )
                        if callable(rope_fn):
                            rr = rope_fn(
                                input_ids=ids_xt,
                                mm_token_type_ids=mm_full[:, :-1].to(torch.int32),
                                image_grid_thw=grid_one,
                                video_grid_thw=None,
                                attention_mask=torch.ones_like(ids_xt),
                            )
                            pos_xt = (rr[0] if isinstance(rr, tuple) else rr).to(device=cur_dev)

                    ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids_xt),), device=str(cur_dev))
                    ctx.pixel_values = cast(torch.FloatTensor, pv)
                    ctx.image_grid_thw = grid_one
                    ctx.position_ids = cast(torch.LongTensor, pos_xt.clone())
                    if vision_kind == "glm53":
                        ctx.mm_token_type_ids = mm_full[:, :-1].contiguous()
                    hf_kwargs_base: dict[str, Any] = {
                        "input_ids": ids_xt,
                        "image_grid_thw": grid_one,
                        "position_ids": pos_xt.clone(),
                        "mm_token_type_ids": mm_full[:, :-1].contiguous(),
                    }
                else:
                    span_start = 4
                    text_len = span_start + num_img_tokens + 12
                    ids_full = torch.randint(8, vocab_size - 8, (1, text_len), generator=g).to(cur_dev)
                    ids_full[0, span_start : span_start + num_img_tokens] = image_token_id
                    pos_full = torch.arange(text_len, device=cur_dev).unsqueeze(0)
                    labels = (
                        torch.randint(8, vocab_size - 8, (1, text_len), generator=g).to(cur_dev)[:, 1:].contiguous()
                    )

                    ctx = SequenceContext.from_input_ids(
                        (cast(torch.LongTensor, ids_full[:, :-1].contiguous()),), device=str(cur_dev)
                    )
                    ctx.pixel_values = cast(torch.FloatTensor, pv)
                    ctx.position_ids = cast(torch.LongTensor, pos_full[:, :-1].contiguous())
                    hf_kwargs_base = {
                        "input_ids": ids_full[:, :-1].contiguous(),
                        "position_ids": pos_full[:, :-1].contiguous(),
                        "mm_token_type_ids": (ids_full[:, :-1] == image_token_id).long().contiguous(),
                    }

                setattr(ctx, "_f3_labels", labels)
                setattr(ctx, "_f3_hf_kwargs", hf_kwargs_base)
                setattr(ctx, "_f3_pv_template", pv)
                lc_batch = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)
                lc = lc_batch[0]
                _move_loss_ctx_to_device(lc, cur_dev)
                out.append((ctx, lc))
            return out

        def hf_runner(sample_in: Any, sample_target: Any) -> dict[str, Any]:
            hf_model.zero_grad(set_to_none=True)
            hf_pv = getattr(sample_in, "_f3_pv_template").detach().clone().requires_grad_(True)
            kwargs = dict(getattr(sample_in, "_f3_hf_kwargs"))
            kwargs["pixel_values"] = hf_pv
            kwargs["use_cache"] = False
            kwargs = _filter_call_kwargs(hf_model.forward, kwargs)
            with _cpu_kernel_shims():
                out = hf_model(**kwargs)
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
                "params": dict(hf_model.named_parameters()),
            }

        return hf_runner, xt_model, make_samples

    return build_model_from_hf, build_reduced_hf_twin


def make_internal_text_samples(
    vocab_size: int | None = None, device: torch.device | str | None = None, seq_len: int = 16
) -> Callable[[BaseModel], tuple[SequenceContext, Any]]:
    """``build_sample_inputs`` factory producing fresh text-only ``(seq_ctx, loss_ctx)`` for internal I-gates."""
    fallback_dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    def build_sample_inputs(model: BaseModel) -> tuple[SequenceContext, Any]:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = fallback_dev
        vocab = vocab_size
        if vocab is None:
            mcfg = model.config
            tcfg = getattr(mcfg, "text_config", None) or mcfg
            vocab = int(getattr(tcfg, "vocab_size", 32000))
        # 消费调用方 _sample_inputs_with_seed 设置的默认 RNG 流，确保 Domino 微批 0/1 输入不同。
        ids = torch.randint(8, max(16, vocab - 8), (1, seq_len)).to(dev)
        labels = torch.randint(8, max(16, vocab - 8), (1, seq_len)).to(dev)
        ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
        ctx.position_ids = cast(torch.LongTensor, torch.arange(seq_len, device=dev).unsqueeze(0))
        lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
        _move_loss_ctx_to_device(lc, dev)
        return ctx, lc

    return build_sample_inputs


def make_internal_vlm_samples(
    vision_kind: str,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    seq_len: int = 16,
) -> Callable[[BaseModel], tuple[SequenceContext, Any]]:
    """``build_sample_inputs`` factory producing genuine multimodal inputs for internal I-gates.

    ``vision_kind`` supports ``"qwen"`` (Qwen3-VL/Qwen3.5), ``"glm53"``, ``"intern"`` (InternS1/InternVL),
    and ``"deepseek_v41"``. Every random tensor consumes the caller's default RNG stream (seeded by
    ``_sample_inputs_with_seed``), so Domino micro-batches receive genuinely distinct samples.
    """
    if vision_kind not in ("qwen", "glm53", "intern", "deepseek_v41"):
        raise ValueError(f"Unsupported vision_kind {vision_kind!r}")
    fallback_dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    def build_sample_inputs(model: BaseModel) -> tuple[SequenceContext, Any]:
        try:
            first_param = next(model.parameters())
            dev, model_dtype = first_param.device, first_param.dtype
        except StopIteration:
            dev, model_dtype = fallback_dev, torch.float32
        mcfg = model.config
        tcfg = getattr(mcfg, "text_config", None) or mcfg
        vocab = int(vocab_size) if vocab_size is not None else int(getattr(tcfg, "vocab_size", 32000))
        image_token_id = int(getattr(mcfg, "image_token_id", getattr(tcfg, "image_token_id", vocab - 1)))
        lo = 8
        hi = max(lo + 2, min(vocab - 8, image_token_id))
        if hi <= lo:
            lo, hi = 0, max(2, vocab)
        vc = getattr(mcfg, "vision_config", None)

        if vision_kind in ("qwen", "glm53"):
            merge = int(getattr(vc, "spatial_merge_size", 2))
            patch = int(getattr(vc, "patch_size", 16))
            tps = int(getattr(vc, "temporal_patch_size", 2))
            in_c = int(getattr(vc, "in_channels", 3))
            placeholder_idx = 5
            text_after = max(4, seq_len - placeholder_idx - 1)
            text_len = placeholder_idx + 1 + text_after
            ids = torch.randint(lo, hi, (1, text_len)).to(dev)
            ids[0, placeholder_idx] = image_token_id
            labels = torch.randint(lo, hi, (1, text_len)).to(dev)
            pixel_values = (torch.randn(merge * merge, in_c * tps * patch * patch) * 0.4).to(
                device=dev, dtype=model_dtype
            )
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
            ctx.position_ids = cast(torch.LongTensor, torch.arange(text_len, device=dev).unsqueeze(0))
            ctx.image_grid_thw = torch.tensor([[1, merge, merge]], dtype=torch.long, device=dev)
            ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
            if vision_kind == "glm53":
                mm_types = torch.zeros((1, text_len), dtype=torch.long, device=dev)
                mm_types[0, placeholder_idx] = 1
                ctx.mm_token_type_ids = cast(torch.LongTensor, mm_types)
        elif vision_kind == "intern":
            image_size_raw = getattr(vc, "image_size", 448)
            img_side = int(image_size_raw[0] if isinstance(image_size_raw, (list, tuple)) else image_size_raw)
            patch_raw = getattr(vc, "patch_size", (14, 14))
            patch_side = int(patch_raw[0] if isinstance(patch_raw, (list, tuple)) else patch_raw)
            in_c = int(getattr(vc, "num_channels", 3))
            proj_cfg = getattr(mcfg, "projector_config", None)
            downsample_ratio = float(getattr(mcfg, "downsample_ratio", getattr(proj_cfg, "downsample_ratio", 0.5)))
            num_img_tokens = max(1, int((img_side // patch_side) * downsample_ratio) ** 2)
            span_start = 4
            text_after = max(4, seq_len - span_start - num_img_tokens)
            text_len = span_start + num_img_tokens + text_after
            ids = torch.randint(lo, hi, (1, text_len)).to(dev)
            ids[0, span_start : span_start + num_img_tokens] = image_token_id
            labels = torch.randint(lo, hi, (1, text_len)).to(dev)
            pixel_values = (torch.randn(1, in_c, img_side, img_side) * 0.4).to(device=dev, dtype=model_dtype)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
            ctx.position_ids = cast(torch.LongTensor, torch.arange(text_len, device=dev).unsqueeze(0))
            ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
        else:
            from xtuner.v1.data_proto import ModalityId
            from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra, image_span

            patch = int(getattr(vc, "patch_size", 14))
            proj_cfg = getattr(mcfg, "projector_config", None)
            downsample_ratio = max(1, int(getattr(proj_cfg, "downsample_ratio", 3)))
            rows, cols = 4, 6
            span_ids, span_markers = image_span(
                -(-rows // downsample_ratio), -(-cols // downsample_ratio), image_token_id
            )
            text_before = 4
            text_after = max(4, seq_len - text_before - len(span_ids))
            ids_list = (
                torch.randint(lo, hi, (text_before,)).tolist()
                + span_ids
                + torch.randint(lo, hi, (text_after,)).tolist()
            )
            markers_list = [TEXT] * text_before + span_markers + [TEXT] * text_after
            text_len = len(ids_list)
            ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
            markers = torch.tensor([markers_list], dtype=torch.long, device=dev)
            mm_types = torch.full((1, text_len), int(ModalityId.TEXT), dtype=torch.long, device=dev)
            mm_types[markers != TEXT] = int(ModalityId.IMAGE)
            labels = torch.full((1, text_len), IGNORE_INDEX, dtype=torch.long, device=dev)
            for t in range(text_len - 1):
                if markers_list[t] == TEXT and markers_list[t + 1] == TEXT:
                    labels[0, t] = ids[0, t + 1]
            pixel_values = (torch.randn(rows * cols, 3, patch, patch) * 0.4).to(device=dev, dtype=model_dtype)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
            ctx.position_ids = cast(torch.LongTensor, torch.arange(text_len, device=dev).unsqueeze(0))
            ctx.image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long, device=dev)
            ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
            ctx.mm_token_type_ids = cast(torch.LongTensor, mm_types)
            ctx.extras["v41_image_markers"] = V41ImageMarkersExtra(markers=markers)
        lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
        _move_loss_ctx_to_device(lc, dev)
        return ctx, lc

    return build_sample_inputs


def configure_eager_backends(cfg: Any) -> None:
    """Shared runtime config mutator: eager attention on text/vision and torch sparse-MLA backends when present."""
    targets = [getattr(cfg, "attention", None), getattr(cfg, "vision_config", None)]
    tcfg = getattr(cfg, "text_config", None)
    if tcfg is not None:
        targets.append(getattr(tcfg, "attention", None))
    for att in targets:
        if att is None:
            continue
        if hasattr(att, "attn_impl"):
            att.attn_impl = "eager_attention"
        for bfield in ("sparse_mla_backend", "indexer_backend"):
            if hasattr(att, bfield):
                setattr(att, bfield, "torch")


_orig_histc = torch.histc
_orig_repeat_interleave = torch.Tensor.repeat_interleave


def _cpu_safe_histc(input: torch.Tensor, bins: int, min: float, max: float) -> torch.Tensor:
    if input.device.type == "cpu" and input.dtype == torch.int64:
        return _orig_histc(input.float(), bins=bins, min=min, max=max)
    return _orig_histc(input, bins=bins, min=min, max=max)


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
    with patch("torch.histc", _cpu_safe_histc), patch("torch.Tensor.repeat_interleave", _cpu_safe_repeat_interleave):
        yield


def dsv41_torch_moe_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    """``forward_fn`` for DeepSeek-V4.1 reduced gates: pure-torch expert loop replaces grouped GEMM."""
    with torch_moe_path(), _cpu_kernel_shims():
        return model(seq_ctx, loss_ctx)


def _load_hf_safetensors_into_memory(hf_dir: Path) -> dict[str, torch.Tensor]:
    """Read all HF safetensors shards from disk into a CPU state dict (module-level for worker pickling)."""
    raw_sd: dict[str, torch.Tensor] = {}
    idx_file = hf_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text())["weight_map"]
        shard_names = sorted(set(wm.values()))
    else:
        shard_names = ["model.safetensors"]
    for sname in shard_names:
        with safe_open(str(hf_dir / sname), framework="pt", device="cpu") as handle:
            for k in handle.keys():
                raw_sd[k] = handle.get_tensor(k)
    return raw_sd


def make_dsv41_text_twin_builders(
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    m2_dtype: torch.dtype = torch.float32,
    m2_device: str | torch.device | None = None,
    num_layers: int = 2,
    num_experts: int = 16,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """DeepSeek-V4.1 text reduced twin: XT ``DeepseekV41Config`` vs AutoModel ``DeepseekV41ForCausalLM`` from disk."""
    from xtuner._testing.deepseek_v41_automodel import load_automodel_deepseek_v41
    from xtuner.v1.model.deepseek_v41 import DeepseekV41Config

    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    m2_dev = torch.device(m2_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    reduced_cache: dict[str, Path] = {}

    def m2_cfg_mutator(cfg: Any) -> None:
        configure_eager_backends(cfg)

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir), num_layers=num_layers, num_experts=num_experts, disable_engram=True, keep_vision=False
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
        reference = load_automodel_deepseek_v41()
        from nemo_automodel.components.models.common import BackendConfig

        rdir = reduced_dir(hf_dir)
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = _local_cuda_device() if use_m3 else m2_dev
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
        raw_sd = _load_hf_safetensors_into_memory(rdir)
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
                _move_loss_ctx_to_device(lc, cur_dev)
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
    num_layers: int = 2,
    num_experts: int = 16,
) -> tuple[Callable[[Path], BaseModel], Callable[[Path], tuple[Any, Any, Any]]]:
    """DeepSeek-V4.1 full-VLM reduced twin: XT ``DeepseekV41BaseConfig`` vs AutoModel ``DeepseekV41ForCausalLM``.

    Builds the SigLIP-style vision tower (``vision_tower``), aligner (``multi_modal_projector``) and 2-layer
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
            num_experts=num_experts,
        )
    from xtuner._testing.deepseek_v41_automodel import load_automodel_deepseek_v41
    from xtuner.v1.data_proto import ModalityId
    from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra, image_span
    from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig

    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    m2_dev = torch.device(m2_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    reduced_cache: dict[str, Path] = {}

    def backbone_cfg_mutator(cfg: Any) -> None:
        configure_eager_backends(cfg)
        tcfg = getattr(cfg, "text_config", cfg)
        tcfg.router = tcfg.router.model_copy(update={"vision_bias": True})

    def m2_cfg_mutator(cfg: Any) -> None:
        backbone_cfg_mutator(cfg)

    def reduced_dir(hf_dir: Path) -> Path:
        key = str(Path(hf_dir).resolve())
        if key not in reduced_cache:
            reduced_cache[key] = materialize_reduced_hf_checkpoint(
                Path(hf_dir),
                num_layers=num_layers,
                num_experts=num_experts,
                disable_engram=True,
                keep_vision=True,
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
        reference = load_automodel_deepseek_v41()
        from nemo_automodel.components.models.common import BackendConfig

        rdir = reduced_dir(hf_dir)
        use_m3 = os.environ.get("XTUNER_HF_IMPL") == "false"
        cur_dev = _local_cuda_device() if use_m3 else m2_dev
        cur_dtype = dtype if use_m3 else m2_dtype
        xt_model = load_xt_model_from_disk(
            rdir,
            cfg_cls=DeepseekV41BaseConfig,
            device=cur_dev,
            dtype=cur_dtype,
            cfg_mutator=None if use_m3 else m2_cfg_mutator,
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
        raw_sd = _load_hf_safetensors_into_memory(rdir)
        native_sd = theirs.state_dict_adapter.from_hf(raw_sd)
        target_keys = set(theirs.state_dict().keys())
        filtered_sd = {k: v for k, v in native_sd.items() if k in target_keys}
        theirs.load_state_dict(filtered_sd, strict=True)
        theirs.eval()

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
            ids = torch.tensor([ids_list], dtype=torch.long, device=cur_dev)
            markers = torch.tensor([markers_list], dtype=torch.long, device=cur_dev)
            mm_types = torch.full((1, seq_len), int(ModalityId.TEXT), dtype=torch.long, device=cur_dev)
            mm_types[markers != TEXT] = int(ModalityId.IMAGE)
            labels = torch.full((1, seq_len), IGNORE_INDEX, dtype=torch.long, device=cur_dev)
            for t in range(seq_len - 1):
                if markers_list[t] == TEXT and markers_list[t + 1] == TEXT:
                    labels[0, t] = ids[0, t + 1]
            pixel_values = (torch.randn(rows * cols, 3, patch_size, patch_size, generator=g) * 0.4).to(
                device=cur_dev, dtype=cur_dtype
            )
            grid = torch.tensor([[1, rows, cols]], dtype=torch.long, device=cur_dev)
            pos = torch.arange(seq_len, device=cur_dev).unsqueeze(0)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(cur_dev))
            ctx.position_ids = cast(torch.LongTensor, pos)
            ctx.image_grid_thw = grid
            ctx.pixel_values = cast(torch.FloatTensor, pixel_values)
            ctx.mm_token_type_ids = cast(torch.LongTensor, mm_types)
            ctx.extras["v41_image_markers"] = V41ImageMarkersExtra(markers=markers)
            lc = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
            _move_loss_ctx_to_device(lc, cur_dev)
            setattr(ctx, "_f3_labels", labels)
            setattr(ctx, "_f3_pv_template", pixel_values)
            setattr(
                ctx,
                "_f3_hf_kwargs",
                {
                    "input_ids": ids,
                    "position_ids": pos,
                    "attention_mask": torch.ones_like(ids),
                    "image_grid_hws": grid[:, 1:].contiguous(),
                    "vision_token_types": markers,
                },
            )
            return ctx, lc

        def make_samples() -> list[tuple[Any, Any]]:
            return [make_row(22, 3, 3), make_row(17, 6, 3)]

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
