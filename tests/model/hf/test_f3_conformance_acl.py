"""Strict F3 Test ACL（``xtuner/_testing/model_conformance.py``）单元契约与端到端行为测试。

- TestVerifyHFCheckpointDir
  - test_missing_config_raises_file_not_found  缺少 config.json 时抛 FileNotFoundError
  - test_missing_index_shard_raises_file_not_found  model.safetensors.index.json 中任一引用分片缺失时抛 FileNotFoundError
  - test_missing_single_safetensors_raises_file_not_found  无索引且缺 model.safetensors 时抛 FileNotFoundError
  - test_valid_index_and_single_file_dirs_pass  完整分片索引目录与单文件目录均通过校验并返回原 Path
  - test_empty_index_weight_map_raises_value_error  model.safetensors.index.json 的 weight_map 为空字典时抛 ValueError
- TestModelConformanceSpecContract
  - test_rejects_empty_hf_checkpoint_env_var  hf_checkpoint_env_var 为空串或纯空白时构造即抛 ValueError
  - test_rejects_empty_waiver_rationale  waivers 含空串或纯空白理由时构造即抛 ValueError
  - test_rejects_unwaivable_unknown_and_dual_waiver_keys  waivers 拒绝 M1/DCP/FSDP2_HYGIENE、未知/拼写错误键与同时豁免 M2+M3
  - test_locked_tolerances_and_no_loosening_knobs  M1/M2/M3 常量与 APPROVED_M2_BOUNDS 锁定为 F3 规定值且 SPEC 拒绝放宽参数与 5 个已删逃生口
  - test_op_conformance_spec_rejects_is_available_fn_and_bad_availability_kwargs  OpConformanceSpec 拒绝自由回调 is_available_fn 且校验 availability_kwargs 键为非空字符串
  - test_m1_exempt_keys_enforces_approved_allowlist  m1_source_conversion_exempt_keys 仅允许 APPROVED_M1_EXEMPT_KEYS 中已登记键，未登记即抛 ValueError
  - test_m1_source_parity_is_falsifiable  翻转 1 bit、丢弃普通/豁免键、空张量、源缺键、错 shape 或豁免键 NaN/大偏差均触发 M1 源盘一致性断言
  - test_core_files_have_zero_skip_ast  F3 引擎、op_conformance、synthetic_conformance、_mounted_conformance 与 11 个 per-family 文件 AST 零 skip
- TestVLMMediaGradientGate
  - test_assert_nonzero_media_grad_direct  assert_nonzero_media_grad 对 None/全零/非有限梯度报错、非零梯度通过
  - test_m2_media_gate_fails_on_missing_or_zero_grad_even_when_logits_match  两侧 logits 完全一致时，XT 或 HF 任一侧 pixel_values.grad 为 None 或全零仍被 M2 拦截
  - test_m2_media_gate_passes_when_both_sides_nonzero  双侧 pixel_values.grad 非零且数值一致时 M2 正常通过
  - test_waived_m2_enforces_approved_bounds_and_media_grad  M2 被豁免时按 APPROVED_M2_BOUNDS 紧上界执行全量数值断言：界内通过、超界/NaN/零媒体梯度均报错
  - test_waived_m2_rejects_unapproved_family_but_accepts_legacy_name  未备案 family 或无法映射的 name 拒绝 waiver；合法 name 兼容旧 spec 无 family 写法
  - test_video_only_pixel_values_videos_gate_enforced  样本仅含 pixel_values_videos（无 pixel_values）时同样强制核验双侧视频梯度非零
- TestM2AntiVacuousGuards
  - test_m2_fails_when_second_sample_diverges_even_if_first_matches  样本 0 一致但样本 1 logits 偏离时 M2 必须抛 AssertionError，且干净双样本正常通过
  - test_m2_fails_when_both_sides_produce_zero_inputs_embeds_grad  双侧 inputs_embeds.grad 均为全零有限张量且前向一致时 M2 必须拒绝 0==0 假绿
- TestDisabledCapabilityNotApplicable
  - test_dp2ep_and_ep_disabled_on_dense_pass_without_skip  Dense 模型 supports_dp2ep=False / supports_ep=False 显式不适用通过且不抛 SkipTest
  - test_disabled_ep_fails_if_model_claims_ep  模型 config.ep_size>1 时 supports_dp2ep=False 的显式不适用断言能抓出误标
  - test_unmounted_env_fails_red_without_skip  环境变量未设置时严格门禁抛 RuntimeError 而不回退本地目录或 SkipTest
- TestStrictF3EndToEndLocalCheckpoint
  - test_full_suite_on_real_local_safetensors_checkpoint  真实本地 safetensors 目录上跑全部 13 个严格门禁方法（0 跳过），验证独立磁盘加载、M1=0.0、M2 FP32 1e-5 与 I6 DCP
- TestHardenedM3DistributedGuards
  - test_m3_positive_two_rank_fsdp2_gloo  双 rank Gloo FSDP2 真实分片 + train() + 生产探针梯度非零通过 M3
  - test_m3_negative_unsharded_and_eval_models_fail  未分片与 eval() 模型被 M3 硬断言拒绝
- TestM3MoERouteReplayGate
  - test_capture_hf_routed_experts_aligns_physical_layers_and_skips_dense  按物理层号对齐捕获 HF 路由索引（含前导 Dense 层）且 Dense 模型零挂钩返回 None
  - test_m3_two_pass_free_routing_and_route_aligned_grad_gate  双阶段 M3 验证无回放自由路由前向与回放对齐反向梯度，任一阶段超锁定容差即失败
- TestDistributedGatePortRetry
  - test_run_distributed_gate_retries_eaddrinuse_with_fresh_port  EADDRINUSE / address already in use 时重新绑定端口重试并在上限内成功
  - test_run_distributed_gate_eaddrinuse_exhausts_five_attempts  持续 EADDRINUSE 时恰好尝试 5 次后原样上抛 ProcessRaisedException
  - test_run_distributed_gate_non_eaddrinuse_does_not_retry  非 EADDRINUSE 的 ProcessRaisedException 首次即原样上抛不重试
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import socket
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from transformers import Qwen2Config, Qwen2ForCausalLM
from xtuner._testing.model_conformance import (
    APPROVED_M1_EXEMPT_KEYS,
    APPROVED_M2_BOUNDS,
    COMPILE_ATOL,
    COMPILE_BF16_GRAD_REL_L2_TOL,
    COMPILE_BF16_PARAM_GRAD_REL_L2_TOL,
    COMPILE_GRAD_REL_L2_TOL,
    COMPILE_PARAM_GRAD_REL_L2_TOL,
    COMPILE_RTOL,
    DOMINO_GRAD_REL_L2_TOL,
    DOMINO_PARAM_GRAD_REL_L2_TOL,
    I_GATE_ATOL,
    I_GATE_RTOL,
    M1_ATOL,
    M1_RTOL,
    M2_BF16_ATOL,
    M2_BF16_RTOL,
    M2_FP32_ATOL,
    M2_FP32_LOSS_ATOL,
    M2_FP32_LOSS_RTOL,
    M2_FP32_REL_L2_TOL,
    M2_FP32_RTOL,
    M3_GRAD_REL_L2_TOL,
    M3_LOGITS_REL_L2_TOL,
    M3_LOSS_RTOL,
    ModelConformanceSpec,
    ModelConformanceSuite,
    _assert_m1_source_parity,
    _assert_m3_model_state,
    _is_eaddrinuse,
    _m2_twin_default_check,
    _m3_default_worker,
    _m3_twin_default_check,
    _run_distributed_gate,
    assert_nonzero_media_grad,
    verify_hf_checkpoint_dir,
)
from xtuner._testing.op_conformance import OpConformanceSpec
from xtuner._testing.synthetic_conformance import SyntheticModelConformanceSpec
from xtuner._testing.synthetic_conformance import _run_distributed_gate as _run_synthetic_distributed_gate
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.module.decoder_layer import MoEFFN, MoEFFNConfig
from xtuner.v1.ops.base import OpBackendConfig


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FAMILIES = (
    "qwen2",
    "qwen3",
    "qwen3_vl",
    "qwen3_5",
    "deepseek_v3",
    "deepseek_v41",
    "gpt_oss",
    "glm52",
    "glm53",
    "intern_s1",
    "internvl",
)
_ENV_NAME = "XTUNER_TEST_F3_CONTRACT_HF_DIR"


def _write_sharded_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 2}))
    save_file({"a.weight": torch.ones(4, 4)}, str(root / "model-00001-of-00002.safetensors"))
    save_file({"b.weight": torch.zeros(4, 4)}, str(root / "model-00002-of-00002.safetensors"))
    index = {
        "metadata": {"total_size": 256},
        "weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"},
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return root


class TestVerifyHFCheckpointDir:
    """``verify_hf_checkpoint_dir`` 磁盘 config 与 safetensors 分片存在性契约。"""

    def test_missing_config_raises_file_not_found(self, tmp_path: Path) -> None:
        # 目录存在但缺 config.json 时立即抛 FileNotFoundError；目录本身不存在同样抛 FileNotFoundError
        with pytest.raises(FileNotFoundError, match="config.json"):
            verify_hf_checkpoint_dir(tmp_path)
        with pytest.raises(FileNotFoundError):
            verify_hf_checkpoint_dir(tmp_path / "nonexistent")

    def test_missing_index_shard_raises_file_not_found(self, tmp_path: Path) -> None:
        # index 引用的第二个分片被删掉后必须抛 FileNotFoundError 并指出缺失分片名
        ckpt = _write_sharded_checkpoint(tmp_path / "sharded")
        assert verify_hf_checkpoint_dir(ckpt) == ckpt
        (ckpt / "model-00002-of-00002.safetensors").unlink()
        with pytest.raises(FileNotFoundError, match="model-00002-of-00002.safetensors"):
            verify_hf_checkpoint_dir(ckpt)

    def test_missing_single_safetensors_raises_file_not_found(self, tmp_path: Path) -> None:
        # 无索引目录缺 model.safetensors 抛 FileNotFoundError；补齐单文件后校验通过
        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(FileNotFoundError, match="model.safetensors"):
            verify_hf_checkpoint_dir(tmp_path)
        save_file({"w": torch.ones(2, 2)}, str(tmp_path / "model.safetensors"))
        assert verify_hf_checkpoint_dir(tmp_path) == tmp_path

    def test_valid_index_and_single_file_dirs_pass(self, tmp_path: Path) -> None:
        # 完整索引分片目录与完整单文件目录均原样返回 Path 对象
        idx_dir = _write_sharded_checkpoint(tmp_path / "idx")
        one_dir = tmp_path / "single"
        one_dir.mkdir()
        (one_dir / "config.json").write_text("{}")
        save_file({"w": torch.ones(2, 2)}, str(one_dir / "model.safetensors"))
        assert verify_hf_checkpoint_dir(idx_dir) == idx_dir
        assert verify_hf_checkpoint_dir(one_dir) == one_dir

    def test_empty_index_weight_map_raises_value_error(self, tmp_path: Path) -> None:
        # index.json 存在但 weight_map 为空 {} 时抛 ValueError（不允许空映射绕过权重分片核验）
        (tmp_path / "config.json").write_text("{}")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
        with pytest.raises(ValueError, match="weight_map"):
            verify_hf_checkpoint_dir(tmp_path)


class TestModelConformanceSpecContract:
    """``ModelConformanceSpec`` 挂载盘强制字段、waivers 审计与容差锁定契约。"""

    def test_rejects_empty_hf_checkpoint_env_var(self) -> None:
        # hf_checkpoint_env_var 为空串、纯空白或非字符串时 __post_init__ 直接拒绝
        for bad in ("", "   ", None):
            with pytest.raises(ValueError, match="hf_checkpoint_env_var"):
                ModelConformanceSpec(name="BadEnv", hf_checkpoint_env_var=bad)  # type: ignore[arg-type]

    def test_rejects_empty_waiver_rationale(self) -> None:
        # waivers 理由为空串或纯空白时构造失败；非空理由正常保留
        for bad_reason in ("", "   ", None):
            with pytest.raises(ValueError, match="waiver"):
                ModelConformanceSpec(
                    name="BadWaiver",
                    hf_checkpoint_env_var="SOME_HF_DIR",
                    waivers={"M2": bad_reason},  # type: ignore[dict-item]
                )
        ok = ModelConformanceSpec(
            name="OkWaiver", hf_checkpoint_env_var="SOME_HF_DIR", waivers={"M2": "audited reason"}
        )
        assert ok.waivers == {"M2": "audited reason"}

    def test_rejects_unwaivable_unknown_and_dual_waiver_keys(self) -> None:
        # M1/DCP/FSDP2_HYGIENE 不可豁免，未知或拼写错误键同样拒绝，且禁止同时豁免 M2 与 M3
        for bad_key in ("M1", "DCP", "FSDP2_HYGIENE", "m2", "UNKNOWN_GATE"):
            with pytest.raises(ValueError, match="waiver"):
                ModelConformanceSpec(name="BadGate", hf_checkpoint_env_var="SOME_HF_DIR", waivers={bad_key: "reason"})
        with pytest.raises(ValueError, match="both M2 and M3"):
            ModelConformanceSpec(
                name="DualM2M3",
                hf_checkpoint_env_var="SOME_HF_DIR",
                waivers={"M2": "reason m2", "M3": "reason m3"},
            )

    def test_locked_tolerances_and_no_loosening_knobs(self) -> None:
        # F3 锁定容差常量值精确匹配人工校准结果，且 SPEC 不接受 m2_rtol/m2_atol/rtol/atol 放宽字段
        assert (M1_RTOL, M1_ATOL) == (0.0, 0.0)
        assert (M2_FP32_RTOL, M2_FP32_ATOL) == (5e-5, 5e-5)
        assert (M2_FP32_LOSS_RTOL, M2_FP32_LOSS_ATOL) == (1e-5, 1e-5)
        assert M2_FP32_REL_L2_TOL == 1e-5
        assert (M2_BF16_RTOL, M2_BF16_ATOL) == (1e-2, 1e-2)
        assert (I_GATE_RTOL, I_GATE_ATOL) == (1e-4, 1e-5)
        assert (COMPILE_RTOL, COMPILE_ATOL) == (1e-3, 1e-3)
        assert (COMPILE_GRAD_REL_L2_TOL, COMPILE_PARAM_GRAD_REL_L2_TOL) == (1e-3, 1e-2)
        assert (COMPILE_BF16_GRAD_REL_L2_TOL, COMPILE_BF16_PARAM_GRAD_REL_L2_TOL) == (2e-2, 5e-2)
        assert (DOMINO_GRAD_REL_L2_TOL, DOMINO_PARAM_GRAD_REL_L2_TOL) == (1e-4, 5e-4)
        assert (M3_LOSS_RTOL, M3_LOGITS_REL_L2_TOL, M3_GRAD_REL_L2_TOL) == (3e-2, 8e-2, 1e-1)
        assert APPROVED_M2_BOUNDS == {"deepseek_v3": (5e-4, 5e-4)}
        assert "check_values" not in inspect.signature(_m2_twin_default_check).parameters
        spec = ModelConformanceSpec(name="DefaultFamily", hf_checkpoint_env_var="SOME_HF_DIR")
        assert spec.family is None
        for kwargs in (
            {"m2_rtol": 1.0},
            {"m2_atol": 1.0},
            {"rtol": 1e-2},
            {"atol": 1e-2},
            {"m2_check_fn": lambda s: None},
            {"m3_check_fn": lambda s: None},
            {"dcp_check_fn": lambda s: None},
            {"supports_hf_roundtrip": False},
            {"supports_dcp_roundtrip": False},
        ):
            with pytest.raises(TypeError):
                ModelConformanceSpec(name="NoKnob", hf_checkpoint_env_var="SOME_HF_DIR", **kwargs)  # type: ignore[arg-type]

    def test_op_conformance_spec_rejects_is_available_fn_and_bad_availability_kwargs(self) -> None:
        # OpConformanceSpec 删除 is_available_fn 自由回调逃生口并强校验 availability_kwargs 键为非空字符串
        base_kwargs: dict[str, Any] = {
            "name": "dummy_op",
            "op": SimpleNamespace(),
            "make_inputs": lambda dtype, dev: (torch.zeros(1, dtype=dtype, device=dev),),
            "call_op": lambda op, ins: ins[0],
            "fp64_math_gold_fn": lambda x: x,
        }
        with pytest.raises(TypeError):
            OpConformanceSpec(**base_kwargs, is_available_fn=lambda _: False)  # type: ignore[call-arg]

        ok = OpConformanceSpec(**base_kwargs, availability_kwargs={"attn_sink": True})
        assert ok.availability_kwargs == {"attn_sink": True}

        for bad_avail in ({"": True}, {"   ": True}, {1: True}, "not_a_mapping"):
            with pytest.raises(ValueError, match="availability_kwargs"):
                OpConformanceSpec(**base_kwargs, availability_kwargs=bad_avail)  # type: ignore[arg-type]

    def test_m1_exempt_keys_enforces_approved_allowlist(self) -> None:
        # m1_source_conversion_exempt_keys 仅放行 APPROVED_M1_EXEMPT_KEYS 已登记键（deepseek_v41 65 视觉 norm + 1 compressor.wkv 共 66 键），未登记即报 ValueError
        # 示例:
        #   family="deepseek_v41", exempt={"vision.norm.weight", "layers.1.attn.compressor.wkv.weight"} -> 通过
        #   family="qwen3", exempt={"model.embed_tokens.weight"} -> ValueError
        expected_v41_keys = frozenset(
            [f"vision.blocks.{i}.{norm}.weight" for i in range(32) for norm in ("norm1", "norm2")]
            + ["vision.norm.weight", "layers.1.attn.compressor.wkv.weight"]
        )
        assert APPROVED_M1_EXEMPT_KEYS == {"deepseek_v41": expected_v41_keys}
        assert len(APPROVED_M1_EXEMPT_KEYS["deepseek_v41"]) == 66

        ok = ModelConformanceSpec(
            name="DeepSeekV41",
            family="deepseek_v41",
            hf_checkpoint_env_var="SOME_HF_DIR",
            m1_source_conversion_exempt_keys=frozenset({"vision.norm.weight", "layers.1.attn.compressor.wkv.weight"}),
        )
        assert ok.m1_source_conversion_exempt_keys == frozenset(
            {"vision.norm.weight", "layers.1.attn.compressor.wkv.weight"}
        )

        for family, bad_keys in (
            ("qwen3", frozenset({"model.embed_tokens.weight"})),
            (None, frozenset({"vision.norm.weight"})),
            ("deepseek_v41", frozenset({"vision.norm.weight", "language_model.embed_tokens.weight"})),
        ):
            with pytest.raises(ValueError, match="APPROVED_M1_EXEMPT_KEYS"):
                ModelConformanceSpec(
                    name="UnapprovedM1",
                    family=family,
                    hf_checkpoint_env_var="SOME_HF_DIR",
                    m1_source_conversion_exempt_keys=bad_keys,
                )

    def test_m1_source_parity_is_falsifiable(self) -> None:
        # 翻转 1 bit、丢弃普通键、丢弃豁免键或豁免键 shape 错位都必须让 M1 源盘一致性断言失败
        spec = cast(
            ModelConformanceSpec, SimpleNamespace(name="M1Parity", m1_source_conversion_exempt_keys=frozenset())
        )
        src = {"model.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        good = {"model.weight": src["model.weight"].clone()}
        _assert_m1_source_parity(spec, src, good)

        flipped = good["model.weight"].clone()
        flipped.view(torch.uint8).flatten()[0] ^= 1
        with pytest.raises(AssertionError, match="byte mismatch"):
            _assert_m1_source_parity(spec, src, {"model.weight": flipped})
        with pytest.raises(AssertionError, match="missing source keys"):
            _assert_m1_source_parity(spec, src, {})

        spec_exempt = cast(
            ModelConformanceSpec,
            SimpleNamespace(name="M1ParityExempt", m1_source_conversion_exempt_keys=frozenset({"conv.weight"})),
        )
        src_exempt = {**src, "conv.weight": torch.ones(2, 3, dtype=torch.bfloat16)}
        saved_exempt = {**good, "conv.weight": torch.ones(2, 3, dtype=torch.float32)}
        _assert_m1_source_parity(spec_exempt, src_exempt, saved_exempt)
        with pytest.raises(AssertionError, match="silently dropped"):
            _assert_m1_source_parity(spec_exempt, src_exempt, good)
        wrong_shape = {**saved_exempt, "conv.weight": torch.ones(3, 2, dtype=torch.float32)}
        with pytest.raises(AssertionError, match="shape mismatch"):
            _assert_m1_source_parity(spec_exempt, src_exempt, wrong_shape)
        empty_saved = {**saved_exempt, "conv.weight": torch.empty(0, dtype=torch.float32)}
        with pytest.raises(AssertionError, match="non-empty"):
            _assert_m1_source_parity(spec_exempt, src_exempt, empty_saved)
        nan_saved = {**saved_exempt, "conv.weight": torch.full((2, 3), float("nan"), dtype=torch.float32)}
        with pytest.raises(AssertionError, match="non-finite"):
            _assert_m1_source_parity(spec_exempt, src_exempt, nan_saved)
        drifted_saved = {**saved_exempt, "conv.weight": torch.full((2, 3), 1.5, dtype=torch.float32)}
        with pytest.raises(AssertionError, match="value drift"):
            _assert_m1_source_parity(spec_exempt, src_exempt, drifted_saved)
        with pytest.raises(AssertionError, match="missing from source"):
            _assert_m1_source_parity(spec_exempt, src, good)

    def test_core_files_have_zero_skip_ast(self) -> None:
        # AST 扫描 _R14_CORE_FILES（含 numerics/dist_workers 拆分模块）与全部 tests/model/<family>/test_conformance.py：零 skip/SkipTest
        paths = [
            _REPO_ROOT / "xtuner" / "_testing" / "model_conformance.py",
            _REPO_ROOT / "xtuner" / "_testing" / "_conformance_numerics.py",
            _REPO_ROOT / "xtuner" / "_testing" / "_conformance_dist_workers.py",
            _REPO_ROOT / "xtuner" / "_testing" / "op_conformance.py",
            _REPO_ROOT / "xtuner" / "_testing" / "synthetic_conformance.py",
            _REPO_ROOT / "tests" / "model" / "_mounted_conformance.py",
        ]
        family_files = [_REPO_ROOT / "tests" / "model" / fam / "test_conformance.py" for fam in _FAMILIES]
        for fp in family_files:
            assert fp.is_file(), f"Missing per-family Tier 2 file: {fp}"
        paths.extend(family_files)

        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert not (
                        (isinstance(node.value, ast.Name) and node.value.id in ("pytest", "unittest"))
                        and node.attr in ("skip", "skipif", "SkipTest")
                    ), f"{path}:{node.lineno} forbidden skip call reference {node.attr}"
                    assert not (node.attr.startswith("skip") and isinstance(node.value, ast.Attribute)), (
                        f"{path}:{node.lineno} forbidden pytest.mark.{node.attr}"
                    )
                if isinstance(node, ast.Name):
                    assert node.id != "SkipTest", f"{path}:{node.lineno} forbidden SkipTest reference"


class _ZeroGradOnBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(grad_output)


class _TinyMediaModel(nn.Module):
    """最小多模态测试模型：文本查表 + 线性视觉投影拼接到 token 表示后映射到 logits。"""

    def __init__(self, *, xt_corrupt: str | None = None, media_key: str = "pixel_values") -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.vision = nn.Linear(6, 8, bias=False)
        self.head = nn.Linear(8, 32, bias=False)
        self.xt_corrupt = xt_corrupt
        self.media_key = media_key

    def forward(self, sample_in: dict[str, torch.Tensor], target: torch.Tensor) -> dict[str, torch.Tensor]:
        pv = sample_in[self.media_key]
        pv_in = pv
        if self.xt_corrupt == "detach":
            pv_in = pv.detach()
        elif self.xt_corrupt == "zero_grad":
            pv_in = _ZeroGradOnBackward.apply(pv)
        vis = self.vision(pv_in).mean(dim=0, keepdim=True).unsqueeze(1).expand(1, sample_in["input_ids"].shape[1], -1)
        h = self.embed(sample_in["input_ids"]) + vis
        logits = self.head(h)
        loss = F.cross_entropy(logits.reshape(-1, 32), target.reshape(-1))
        return {"logits": logits, "loss": loss}


def _build_media_twin_spec(
    env_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    *,
    media_key: str = "pixel_values",
    xt_logit_bias: float = 0.0,
    waivers: dict[str, str] | None = None,
    family: str | None = None,
    name: str | None = None,
) -> ModelConformanceSpec:
    monkeypatch.setenv(_ENV_NAME, str(env_dir))
    hf_ref = _TinyMediaModel(media_key=media_key)
    xt_model = _TinyMediaModel(
        xt_corrupt="zero_grad" if mode == "xt_zero_grad" else ("detach" if mode == "xt_none_grad" else None),
        media_key=media_key,
    )
    with torch.no_grad():
        for p in hf_ref.parameters():
            p.mul_(0.1)
    xt_model.load_state_dict(hf_ref.state_dict())

    def make_samples() -> list[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        # 每次调用返回数值完全相同但存储独立的样本（符合 twin make_samples 契约）
        gen = torch.Generator().manual_seed(99)
        return [
            (
                {
                    "input_ids": torch.tensor([[2, 3, 4, 5]]),
                    media_key: torch.randn(4, 6, generator=gen) * 0.3 + 0.5,
                },
                torch.tensor([[3, 4, 5, 6]]),
            )
        ]

    def hf_runner(sample_in: dict[str, torch.Tensor], target: torch.Tensor) -> dict[str, Any]:
        hf_ref.zero_grad(set_to_none=True)
        pv = sample_in[media_key].detach().clone().requires_grad_(True)
        out = hf_ref({"input_ids": sample_in["input_ids"], media_key: pv}, target)
        out["loss"].backward()
        assert pv.grad is not None
        if mode == "hf_zero_grad":
            pv.grad = torch.zeros_like(pv.grad)
        hf_out_pv = pv if mode != "hf_none_grad" else pv.detach()
        return {
            "logits": out["logits"].detach(),
            "loss": out["loss"].detach(),
            media_key: hf_out_pv,
            "params": dict(hf_ref.named_parameters()),
        }

    def xt_forward(model: Any, sample_in: Any, target: Any) -> Any:
        out = model(sample_in, target)
        if xt_logit_bias:
            out = {**out, "logits": out["logits"] + xt_logit_bias}
        return out

    return ModelConformanceSpec(
        name=name or f"MediaGate-{mode}-{media_key}",
        family=family,
        hf_checkpoint_env_var=_ENV_NAME,
        build_model_from_hf=lambda p: xt_model,
        build_reduced_hf_twin=lambda p: (hf_runner, xt_model, make_samples),
        forward_fn=xt_forward if xt_logit_bias else None,
        waivers=waivers or {},
    )


class TestVLMMediaGradientGate:
    """VLM ``pixel_values.grad`` 非零媒体梯度门禁的单元与 M2 集成可证伪测试。"""

    def test_assert_nonzero_media_grad_direct(self) -> None:
        # None、全零张量、NaN 梯度均报错；正常非零梯度通过
        with pytest.raises(AssertionError):
            assert_nonzero_media_grad(None)
        with pytest.raises(AssertionError):
            assert_nonzero_media_grad(torch.zeros(3, 4))
        with pytest.raises(AssertionError):
            assert_nonzero_media_grad(torch.full((2,), float("nan")))
        assert_nonzero_media_grad(torch.ones(3, 4))

    def test_m2_media_gate_fails_on_missing_or_zero_grad_even_when_logits_match(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 两侧前向 logits/loss 完全一致的前提下，任一侧 pixel_values.grad 为 None 或全零仍报 media 梯度 AssertionError
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        for mode in ("xt_none_grad", "xt_zero_grad", "hf_zero_grad", "hf_none_grad"):
            spec = _build_media_twin_spec(tmp_path, monkeypatch, mode)
            inst = type("_MediaSuite", (ModelConformanceSuite,), {"SPEC": spec})()
            with pytest.raises(AssertionError, match="pixel_values"):
                inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

    def test_m2_media_gate_passes_when_both_sides_nonzero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 正向基线：双侧 pixel_values.grad 非零且匹配时 M2 门禁正常通过
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        spec = _build_media_twin_spec(tmp_path, monkeypatch, "clean")
        inst = type("_MediaSuite", (ModelConformanceSuite,), {"SPEC": spec})()
        inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

    def test_waived_m2_enforces_approved_bounds_and_media_grad(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # M2 豁免仍按 APPROVED_M2_BOUNDS 紧上界做全量数值断言：界内偏移通过，超界偏移/NaN/零媒体梯度均失败
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        within_spec = _build_media_twin_spec(
            tmp_path,
            monkeypatch,
            "clean",
            xt_logit_bias=5e-8,
            waivers={"M2": "audited numerical rounding"},
            family="deepseek_v3",
        )
        within_inst = type("_WaivedWithinSuite", (ModelConformanceSuite,), {"SPEC": within_spec})()
        with pytest.warns(UserWarning, match="M2"):
            within_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        over_spec = _build_media_twin_spec(
            tmp_path,
            monkeypatch,
            "clean",
            xt_logit_bias=2e-3,
            waivers={"M2": "audited numerical rounding"},
            family="deepseek_v3",
        )
        over_inst = type("_WaivedOverSuite", (ModelConformanceSuite,), {"SPEC": over_spec})()
        with pytest.warns(UserWarning, match="M2"), pytest.raises(AssertionError):
            over_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        nan_spec = _build_media_twin_spec(
            tmp_path,
            monkeypatch,
            "clean",
            xt_logit_bias=float("nan"),
            waivers={"M2": "audited numerical rounding"},
            family="deepseek_v3",
        )
        nan_inst = type("_WaivedNanSuite", (ModelConformanceSuite,), {"SPEC": nan_spec})()
        with pytest.warns(UserWarning, match="M2"), pytest.raises(AssertionError, match="non-finite"):
            nan_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        unwaived_spec = _build_media_twin_spec(tmp_path, monkeypatch, "clean", xt_logit_bias=5.0)
        unwaived_inst = type("_UnwaivedMediaSuite", (ModelConformanceSuite,), {"SPEC": unwaived_spec})()
        with pytest.raises(AssertionError):
            unwaived_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        zero_spec = _build_media_twin_spec(
            tmp_path,
            monkeypatch,
            "xt_zero_grad",
            waivers={"M2": "audited numerical rounding"},
            family="deepseek_v3",
        )
        zero_inst = type("_WaivedZeroMediaSuite", (ModelConformanceSuite,), {"SPEC": zero_spec})()
        with pytest.warns(UserWarning, match="M2"), pytest.raises(AssertionError, match="pixel_values"):
            zero_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

    def test_waived_m2_rejects_unapproved_family_but_accepts_legacy_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 未备案 family 或不含已备案家族的 name 拒绝 M2 waiver；旧 spec 的 DeepSeekV3Mounted 名称仍无歧义映射通过
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        for family in ("unregistered_family", None):
            bad_spec = _build_media_twin_spec(
                tmp_path,
                monkeypatch,
                "clean",
                waivers={"M2": "audited numerical rounding"},
                family=family,
            )
            bad_inst = type("_WaivedUnapprovedSuite", (ModelConformanceSuite,), {"SPEC": bad_spec})()
            with pytest.warns(UserWarning, match="M2"), pytest.raises(AssertionError, match="APPROVED_M2_BOUNDS"):
                bad_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        legacy_spec = _build_media_twin_spec(
            tmp_path,
            monkeypatch,
            "clean",
            xt_logit_bias=5e-8,
            waivers={"M2": "audited numerical rounding"},
            name="DeepSeekV3Mounted",
        )
        legacy_inst = type("_WaivedLegacyNameSuite", (ModelConformanceSuite,), {"SPEC": legacy_spec})()
        with pytest.warns(UserWarning, match="M2"):
            legacy_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

    def test_video_only_pixel_values_videos_gate_enforced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 仅含 pixel_values_videos 的样本：双侧视频梯度非零时通过，任一侧视频梯度缺失/全零时报错
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        ok_spec = _build_media_twin_spec(tmp_path, monkeypatch, "clean", media_key="pixel_values_videos")
        ok_inst = type("_VideoSuite", (ModelConformanceSuite,), {"SPEC": ok_spec})()
        ok_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

        for bad_mode in ("xt_zero_grad", "hf_zero_grad", "hf_none_grad"):
            bad_spec = _build_media_twin_spec(tmp_path, monkeypatch, bad_mode, media_key="pixel_values_videos")
            bad_inst = type("_BadVideoSuite", (ModelConformanceSuite,), {"SPEC": bad_spec})()
            with pytest.raises(AssertionError, match="pixel_values_videos"):
                bad_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()


class TestM2AntiVacuousGuards:
    """M2 全样本遍历与通用 ``inputs_embeds`` 参考梯度非零先验的可证伪测试。"""

    @staticmethod
    def _build_inputs_embeds_twin_spec(
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        second_sample_logit_bias: float = 0.0,
        zero_input_grad: bool = False,
    ) -> ModelConformanceSpec:
        work_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(_ENV_NAME, str(work_dir))
        (work_dir / "config.json").write_text("{}")
        save_file({"w": torch.ones(2)}, str(work_dir / "model.safetensors"))

        torch.manual_seed(7)
        hf_proj = nn.Linear(4, 6, bias=False)
        xt_proj = nn.Linear(4, 6, bias=False)
        xt_proj.load_state_dict(hf_proj.state_dict())
        xt_calls = {"n": 0}

        def make_samples() -> list[tuple[torch.Tensor, torch.Tensor]]:
            gen = torch.Generator().manual_seed(123)
            return [
                (torch.randn(1, 3, 4, generator=gen) * 0.5, torch.tensor([[1, 2, 3]])),
                (torch.randn(1, 3, 4, generator=gen) * 0.5, torch.tensor([[4, 5, 0]])),
            ]

        def xt_forward(model: Any, sample_in: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
            call_idx = xt_calls["n"]
            xt_calls["n"] += 1
            emb = sample_in * 0.0 if zero_input_grad else sample_in
            logits = model(emb)
            if call_idx == 1 and second_sample_logit_bias:
                logits = logits + second_sample_logit_bias
            loss = F.cross_entropy(logits.reshape(-1, 6), target.reshape(-1))
            return {"logits": logits, "loss": loss}

        def hf_runner(sample_in: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
            hf_proj.zero_grad(set_to_none=True)
            emb = sample_in.detach().clone().requires_grad_(True)
            logits = hf_proj(emb * 0.0 if zero_input_grad else emb)
            loss = F.cross_entropy(logits.reshape(-1, 6), target.reshape(-1))
            loss.backward()
            return {
                "logits": logits.detach(),
                "loss": loss.detach(),
                "inputs_embeds": emb,
                "params": dict(hf_proj.named_parameters()),
            }

        return ModelConformanceSpec(
            name="M2InputsEmbedsProbe",
            hf_checkpoint_env_var=_ENV_NAME,
            build_reduced_hf_twin=lambda _p: (hf_runner, xt_proj, make_samples),
            forward_fn=xt_forward,
            device="cpu",
        )

    def test_m2_fails_when_second_sample_diverges_even_if_first_matches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 样本 0 完全一致而仅样本 1 logits/loss 偏移时 M2 必须失败；同样两条样本在干净双向下正常通过
        clean_spec = self._build_inputs_embeds_twin_spec(tmp_path / "clean", monkeypatch)
        clean_inst = type("_CleanM2Suite", (ModelConformanceSuite,), {"SPEC": clean_spec})()
        assert clean_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd() is None

        diverge_spec = self._build_inputs_embeds_twin_spec(
            tmp_path / "diverge", monkeypatch, second_sample_logit_bias=5.0
        )
        diverge_inst = type("_DivergeM2Suite", (ModelConformanceSuite,), {"SPEC": diverge_spec})()
        with pytest.raises(AssertionError):
            diverge_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()

    def test_m2_fails_when_both_sides_produce_zero_inputs_embeds_grad(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 双侧前向 logits/loss 完全一致且 inputs_embeds.grad 均为非 None 的全零有限张量时，M2 仍须拒绝 0 == 0 假绿
        zero_spec = self._build_inputs_embeds_twin_spec(tmp_path / "zero_grad", monkeypatch, zero_input_grad=True)
        zero_inst = type("_ZeroGradM2Suite", (ModelConformanceSuite,), {"SPEC": zero_spec})()
        with pytest.raises(AssertionError, match="inputs_embeds"):
            zero_inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()


class _TinyDenseModel(nn.Module):
    def __init__(self, ep_size: int = 1) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"ep_size": ep_size})()
        self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False)])
        self.norm = nn.LayerNorm(8)

    def forward(self, x: Any, y: Any = None) -> dict[str, torch.Tensor]:
        return {"logits": self.norm(self.layers[0](x))}


class TestDisabledCapabilityNotApplicable:
    """关闭能力开关时的显式 not-applicable 断言（严禁 SkipTest / pytest.skip）。"""

    def test_dp2ep_and_ep_disabled_on_dense_pass_without_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Dense 模型 supports_dp2ep=False / supports_ep=False 及各关闭开关均干净返回，不抛 unittest.SkipTest
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        monkeypatch.setenv(_ENV_NAME, str(tmp_path))
        spec = ModelConformanceSpec(
            name="DenseNA",
            hf_checkpoint_env_var=_ENV_NAME,
            build_tiny_config=lambda: _TinyDenseModel(ep_size=1),
            supports_dp2ep=False,
            supports_ep=False,
            supports_sp=False,
            supports_domino=False,
            supports_compile=False,
            supports_ac_carry=False,
            supports_rl_weight_sync=False,
        )
        inst = type("_NASuite", (ModelConformanceSuite,), {"SPEC": spec})()
        for method_name in (
            "test_dp2ep_parity",
            "test_moe_ep_parity",
            "test_sequence_parallel_matches_single_rank",
            "test_domino_micro_batch_loss_and_grad_parity",
            "test_torch_compile_matches_eager",
            "test_activation_checkpointing_preserves_cross_layer_carry_grads",
            "test_rl_weight_iterator_hf_parity",
            "test_decoder_layer_fwd_bwd_bitwise_parity_with_hf",
        ):
            assert getattr(inst, method_name)() is None

    def test_disabled_ep_fails_if_model_claims_ep(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 反证：config.ep_size=2 声称开启 EP 却标 supports_dp2ep=False 时显式不适用断言立即 AssertionError
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        monkeypatch.setenv(_ENV_NAME, str(tmp_path))
        spec = ModelConformanceSpec(
            name="FalseNA",
            hf_checkpoint_env_var=_ENV_NAME,
            build_tiny_config=lambda: _TinyDenseModel(ep_size=2),
            supports_dp2ep=False,
        )
        inst = type("_BadNASuite", (ModelConformanceSuite,), {"SPEC": spec})()
        with pytest.raises(AssertionError, match="ep_size"):
            inst.test_dp2ep_parity()

    def test_unmounted_env_fails_red_without_skip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 环境变量未设置时严格门禁立即 RED（RuntimeError），绝不回退到当前目录或抛出 SkipTest
        monkeypatch.delenv("XTUNER_TEST_F3_DEFINITELY_UNSET_ENV", raising=False)
        spec = ModelConformanceSpec(
            name="MissingMount",
            hf_checkpoint_env_var="XTUNER_TEST_F3_DEFINITELY_UNSET_ENV",
            build_tiny_config=lambda: _TinyDenseModel(),
        )
        inst = type("_MissingMountSuite", (ModelConformanceSuite,), {"SPEC": spec})()
        with pytest.raises(RuntimeError, match="XTUNER_TEST_F3_DEFINITELY_UNSET_ENV"):
            inst.test_dp2ep_parity()
        with pytest.raises(RuntimeError, match="XTUNER_TEST_F3_DEFINITELY_UNSET_ENV"):
            inst.test_dcp_save_load_roundtrip()


def _align_e2e_loss_ctx(lc: Any, dev: torch.device) -> None:
    if isinstance(lc, dict):
        for v in lc.values():
            _align_e2e_loss_ctx(v, dev)
        return
    kw = getattr(lc, "loss_kwargs", None)
    if kw is not None:
        for k, v in list(vars(kw).items()):
            if isinstance(v, torch.Tensor):
                setattr(kw, k, v.to(dev))
        w = getattr(kw, "loss_weight", None)
        if isinstance(w, torch.Tensor):
            kw.loss_weight = w / w.sum().clamp_min(1.0)


class TestStrictF3EndToEndLocalCheckpoint:
    """在真实本地临时 safetensors checkpoint 目录上端到端验证完整严格
    ``ModelConformanceSuite``。"""

    def test_full_suite_on_real_local_safetensors_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 构造真实官方 HF Qwen2 safetensors 落盘目录，双侧独立 from_pretrained / from_hf 跑通全部 13 个门禁方法且零跳过
        hf_cfg_kwargs: dict[str, Any] = dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            attention_dropout=0.0,
            eos_token_id=2,
            bos_token_id=1,
        )
        hf_cfg = Qwen2Config(**hf_cfg_kwargs)
        torch.manual_seed(123)
        hf_model_src = Qwen2ForCausalLM(hf_cfg)
        ckpt_dir = tmp_path / "hf_qwen2"
        cast(Any, hf_model_src).to(torch.bfloat16).save_pretrained(str(ckpt_dir))
        assert (ckpt_dir / "model.safetensors").is_file()
        verify_hf_checkpoint_dir(ckpt_dir)
        monkeypatch.setenv(_ENV_NAME, str(ckpt_dir))
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        loaded_sources: list[tuple[str, str]] = []

        def xt_cfg_from_disk(d: Path) -> Qwen2DenseConfig:
            cfg = Qwen2DenseConfig.from_hf(str(d))
            # 对齐 Qwen2DenseConfig.from_hf 默认的 head_dim 与微型 checkpoint 实际 head_dim=8
            cfg.attention.head_dim = int(json.loads((Path(d) / "config.json").read_text())["head_dim"])
            cfg.compile_cfg = False
            if hasattr(cfg.attention, "attn_impl"):
                setattr(cfg.attention, "attn_impl", "eager_attention")
            return cfg

        def build_model_from_hf(d: Path) -> Any:
            # XTuner 侧每次独立从磁盘目录 from_hf 加载（FP32 CPU 保证 M1/M2 容差严格且跨 CPU/GPU 环境一致）
            cfg = xt_cfg_from_disk(d)
            model = cfg.build()
            model.from_hf(str(d), strict=True, load_device=dev)
            model = model.to(device=dev, dtype=torch.float32).eval()
            assert model.checkpoint_io is not None and model.checkpoint_io.hf_path is not None
            loaded_sources.append(("xt", str(Path(model.checkpoint_io.hf_path).resolve())))
            return model

        def build_sample_inputs(model: Any) -> tuple[SequenceContext, Any]:
            ids = torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23]], dtype=torch.long)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
            ctx.position_ids = cast(torch.LongTensor, torch.arange(8).unsqueeze(0))
            labels = torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29]], dtype=torch.long, device=dev)
            lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
            _align_e2e_loss_ctx(lc, dev)
            return ctx, lc

        # 显式构造 M2/M3 twin 闭包以检查参数内存存储完全独立
        def twin_factory(d: Path) -> tuple[Any, Any, Any]:
            # HF 与 XT 各自从同一磁盘目录 d 独立加载权重，内存地址不共享
            hf_model: Qwen2ForCausalLM = Qwen2ForCausalLM.from_pretrained(
                str(d), dtype=torch.float32, attn_implementation="eager"
            )
            hf_model = cast(Any, hf_model).to(device=dev).train()
            loaded_sources.append(("hf", str(d.resolve())))
            xt_model = build_model_from_hf(d)
            hf_params = dict(hf_model.named_parameters())
            xt_params = list(xt_model.named_parameters())
            assert xt_params and hf_params
            for _, xp in xt_params[:5]:
                assert all(xp.data_ptr() != hp.data_ptr() for hp in hf_params.values()), (
                    "XTuner and HF tensors must not share storage (independent disk load)"
                )

            def make_samples() -> list[tuple[SequenceContext, Any]]:
                samples = []
                for seed, length in ((101, 10), (202, 8)):
                    gen = torch.Generator().manual_seed(seed)
                    ids = torch.randint(2, 60, (1, length), generator=gen).to(dev)
                    emb = (
                        (torch.randn(1, length, 32, generator=gen) * 0.5).detach().to(device=dev, dtype=torch.float32)
                    )
                    ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device=str(dev))
                    ctx.inputs_embeds = cast(torch.FloatTensor, emb)
                    ctx.position_ids = cast(torch.LongTensor, torch.arange(length, device=dev).unsqueeze(0))
                    labels = torch.randint(2, 60, (1, length), generator=gen).to(dev)
                    lc = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
                    _align_e2e_loss_ctx(lc, dev)
                    setattr(ctx, "_f3_labels", labels)
                    samples.append((ctx, lc))
                return samples

            def hf_runner(sample_in: SequenceContext, sample_target: Any) -> dict[str, Any]:
                hf_model.zero_grad(set_to_none=True)
                assert sample_in.inputs_embeds is not None
                emb = sample_in.inputs_embeds.detach().clone().requires_grad_(True)
                out = hf_model(inputs_embeds=emb, position_ids=sample_in.position_ids, use_cache=False)
                logits = out.logits
                loss = F.cross_entropy(logits.float().reshape(-1, 64), getattr(sample_in, "_f3_labels").reshape(-1))
                loss.backward()
                return {
                    "logits": logits.detach(),
                    "loss": loss.detach(),
                    "inputs_embeds": emb,
                    "params": dict(hf_model.named_parameters()),
                }

            return hf_runner, xt_model, make_samples

        spec = ModelConformanceSpec(
            name="LocalTinyQwen2F3",
            hf_checkpoint_env_var=_ENV_NAME,
            build_model_from_hf=build_model_from_hf,
            build_sample_inputs=build_sample_inputs,
            build_reduced_hf_twin=twin_factory,
            device=str(dev),
            supports_rl_weight_sync=True,
            supports_ac_carry=True,
            supports_sp=False,
            supports_ep=False,
            supports_dp2ep=False,
            supports_domino=False,
            supports_compile=False,
        )
        suite_cls = type("_FullF3LocalSuite", (ModelConformanceSuite,), {"SPEC": spec})
        inst = suite_cls()
        method_names = sorted(m for m in dir(ModelConformanceSuite) if m.startswith("test_"))
        assert len(method_names) == 13
        for name in method_names:
            if name == "test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf":
                continue  # M3 由下方双 rank FSDP2 专用用例覆盖
            assert getattr(inst, name)() is None, f"{name} must return cleanly without SkipTest"
        # 确认独立磁盘加载真实发生：XT 与 HF 均从被验证的挂载环境目录读取
        assert any(src == "xt" and path == str(ckpt_dir.resolve()) for src, path in loaded_sources)
        assert any(src == "hf" and path == str(ckpt_dir.resolve()) for src, path in loaded_sources)


# --- Hardened M3: 2-rank FSDP2 positive (Gloo CPU) and unsharded/eval negative guard tests ---


def _m3_local_checkpoint(ckpt_dir: Path) -> Path:
    hf_cfg = Qwen2Config(  # type: ignore[call-arg]
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        eos_token_id=2,
        bos_token_id=1,
    )
    torch.manual_seed(123)
    hf_model_src = Qwen2ForCausalLM(hf_cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_model_src.save_pretrained(str(ckpt_dir))
    return verify_hf_checkpoint_dir(ckpt_dir)


def _build_local_qwen2_fp32(ckpt_dir: Path) -> Any:
    cfg = Qwen2DenseConfig.from_hf(str(ckpt_dir))
    cfg.attention.head_dim = int(json.loads((ckpt_dir / "config.json").read_text())["head_dim"])
    cfg.compile_cfg = False
    if hasattr(cfg.attention, "attn_impl"):
        setattr(cfg.attention, "attn_impl", "eager_attention")
    model = cfg.build()
    model.from_hf(str(ckpt_dir), strict=True, load_device="cpu")
    return model.to(device="cpu", dtype=torch.float32)


def _build_local_qwen2_m3_spec(ckpt_dir: Path) -> ModelConformanceSpec:
    os.environ[_ENV_NAME] = str(ckpt_dir)
    xt_model: Any = None

    def make_samples() -> list[tuple[SequenceContext, Any]]:
        out: list[tuple[SequenceContext, Any]] = []
        for seed, length in ((101, 10), (202, 8)):
            gen = torch.Generator().manual_seed(seed)
            ids = torch.randint(2, 60, (1, length), generator=gen)
            labels = torch.randint(2, 60, (1, length), generator=gen)
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device="cpu")
            ctx.position_ids = cast(torch.LongTensor, torch.arange(length).unsqueeze(0))
            lc = xt_model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
            _align_e2e_loss_ctx(lc, torch.device("cpu"))
            setattr(ctx, "_f3_labels", labels)
            out.append((ctx, lc))
        return out

    def build_reduced_hf_twin(hf_dir: Path) -> tuple[Any, Any, Any]:
        nonlocal xt_model
        xt_model = _build_local_qwen2_fp32(hf_dir)
        hf_model: Any = (
            cast(Any, Qwen2ForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32, attn_implementation="eager"))
            .to("cpu")
            .train()
        )

        def hf_runner(sample_in: SequenceContext, sample_target: Any) -> dict[str, Any]:
            hf_model.zero_grad(set_to_none=True)
            assert sample_in.input_ids is not None
            out = hf_model(
                input_ids=sample_in.input_ids,
                position_ids=sample_in.position_ids,
                attention_mask=torch.ones_like(sample_in.input_ids),
                use_cache=False,
            )
            logits = out.logits
            labels = getattr(sample_in, "_f3_labels")
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
            loss.backward()
            return {"logits": logits.detach(), "loss": loss.detach(), "params": dict(hf_model.named_parameters())}

        return hf_runner, xt_model, make_samples

    return ModelConformanceSpec(
        name="LocalTinyQwen2M3",
        hf_checkpoint_env_var=_ENV_NAME,
        build_model_from_hf=_build_local_qwen2_fp32,
        build_reduced_hf_twin=build_reduced_hf_twin,
        build_fsdp_config=lambda ep_size: FSDPConfig(
            ep_size=ep_size,
            recompute_ratio=0.0,
            torch_compile=False,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
        ),
        key_grad_probe_names=(
            ("layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ),
        device="cpu",
        save_dtype=torch.float32,
    )


def _m3_positive_worker(rank: int, port: int, ckpt_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}", timeout=timedelta(seconds=120)
    )
    try:
        spec = _build_local_qwen2_m3_spec(Path(ckpt_dir))
        inst = type("_M3LocalSuite", (ModelConformanceSuite,), {"SPEC": spec})()
        inst.test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()
    finally:
        dist.destroy_process_group()


def _m3_negative_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}", timeout=timedelta(seconds=120)
    )
    try:
        spec_any: Any = SimpleNamespace(name="M3Negative")
        unsharded = nn.Linear(4, 4)
        try:
            _assert_m3_model_state(spec_any, unsharded)
        except AssertionError as exc:
            assert "FSDP2 sharded" in str(exc), str(exc)
        else:
            raise AssertionError("unsharded model must fail M3 guard")

        sharded = nn.Linear(4, 4)
        from torch.distributed.fsdp import fully_shard

        fully_shard(sharded)
        sharded.eval()
        try:
            _assert_m3_model_state(spec_any, sharded)
        except AssertionError as exc:
            assert "train()" in str(exc), str(exc)
        else:
            raise AssertionError("eval() model must fail M3 guard")

        class _NoopShardModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(4, 4))

            def fully_shard(self, fsdp_cfg: Any) -> Any:
                return self

        class _NoopSpec:
            name = "M3NoopShard"
            key_grad_probe_names = (("weight", "weight"),)

            def build_reduced_hf_twin(self, hf_dir: Path) -> Any:
                return None, _NoopShardModel(), lambda: []

            def build_fsdp_config(self, ep_size: int) -> FSDPConfig:
                return FSDPConfig(ep_size=ep_size, recompute_ratio=0.0, torch_compile=False)

        try:
            _m3_twin_default_check(cast(ModelConformanceSpec, _NoopSpec()), Path("."))
        except AssertionError as exc:
            assert "FSDP2 sharded" in str(exc), str(exc)
        else:
            raise AssertionError("unsharded end-to-end M3 path must fail")
    finally:
        dist.destroy_process_group()


class TestHardenedM3DistributedGuards:
    """M3 双 rank FSDP2 正例与未分片/eval 反例硬断言。"""

    def test_m3_positive_two_rank_fsdp2_gloo(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 双 rank Gloo FSDP2 真实分片 + train() + 生产探针梯度非零：完整 M3 公开门禁通过
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        ckpt = _m3_local_checkpoint(tmp_path / "m3_qwen2")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        mp.spawn(_m3_positive_worker, args=(port, str(ckpt)), nprocs=2, join=True)

    def test_m3_negative_unsharded_and_eval_models_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 未分片模型与 eval() 模型均被 M3 内置硬断言拒绝（完整端到端未分片路径同样失败）
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        mp.spawn(_m3_negative_worker, args=(port,), nprocs=2, join=True)


class _ScaleGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


class _TwoPassRouteModel(nn.Module):
    """最小 2-rank FSDP2 MoE 替身模型：区分无回放自由路由与 rollout_routed_experts 回放路径。"""

    def __init__(self, *, free_logit_bias: float = 0.0, replay_grad_scale: float = 1.0) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 16, bias=False)
        self.free_logit_bias = free_logit_bias
        self.replay_grad_scale = replay_grad_scale
        self.calls: list[tuple[str, bool, torch.Tensor | None]] = []

    def fully_shard(self, fsdp_cfg: FSDPConfig) -> _TwoPassRouteModel:
        from torch.distributed.fsdp import fully_shard

        del fsdp_cfg
        fully_shard(self)
        return self

    def forward(self, seq_ctx: SequenceContext, target: torch.Tensor) -> dict[str, torch.Tensor]:
        assert seq_ctx.inputs_embeds is not None
        routed = seq_ctx.rollout_routed_experts
        if routed is None:
            self.calls.append(("free", torch.is_grad_enabled(), None))
            logits = self.proj(seq_ctx.inputs_embeds) + self.free_logit_bias
        else:
            self.calls.append(("replay", torch.is_grad_enabled(), routed.detach().cpu().clone()))
            # 按回放专家索引确定性调制输出，确保测试真正消费了注入的 rollout_routed_experts
            route_factor = 1.0 + 0.05 * routed[:, 1, :].float().mean(dim=-1).view(1, -1, 1)
            logits = self.proj(seq_ctx.inputs_embeds) * route_factor
            if self.replay_grad_scale != 1.0:
                logits = cast(torch.Tensor, _ScaleGradFn.apply(logits, self.replay_grad_scale))
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))
        return {"logits": logits, "loss": loss}


def _m3_route_replay_worker(rank: int, port: int, ckpt_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["XTUNER_HF_IMPL"] = "false"
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}", timeout=timedelta(seconds=120)
    )
    try:
        torch.manual_seed(77)
        base_weight = torch.randn(16, 8) * 0.4

        def _run_case(*, free_logit_bias: float, replay_grad_scale: float) -> _TwoPassRouteModel:
            hf_proj = nn.Linear(8, 16, bias=False)
            xt_model = _TwoPassRouteModel(free_logit_bias=free_logit_bias, replay_grad_scale=replay_grad_scale)
            with torch.no_grad():
                hf_proj.weight.copy_(base_weight)
                xt_model.proj.weight.copy_(base_weight)

            def make_samples() -> list[tuple[SequenceContext, torch.Tensor]]:
                samples: list[tuple[SequenceContext, torch.Tensor]] = []
                for seed, length in ((11, 6), (22, 5)):
                    gen = torch.Generator().manual_seed(seed)
                    ids = torch.randint(1, 12, (1, length), generator=gen)
                    emb = torch.randn(1, length, 8, generator=gen) * 0.5
                    labels = torch.randint(0, 16, (1, length), generator=gen)
                    ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device="cpu")
                    ctx.inputs_embeds = cast(torch.FloatTensor, emb)
                    routed = torch.zeros((length, 2, 2), dtype=torch.long)
                    routed[:, 1, :] = torch.randint(0, 4, (length, 2), generator=gen)
                    setattr(ctx, "_expected_routed", routed)
                    samples.append((ctx, labels))
                return samples

            def hf_runner(sample_in: SequenceContext, target: torch.Tensor) -> dict[str, Any]:
                hf_proj.zero_grad(set_to_none=True)
                assert sample_in.inputs_embeds is not None
                routed = getattr(sample_in, "_expected_routed")
                route_factor = 1.0 + 0.05 * routed[:, 1, :].float().mean(dim=-1).view(1, -1, 1)
                logits = hf_proj(sample_in.inputs_embeds) * route_factor
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))
                loss.backward()
                return {
                    "logits": logits.detach(),
                    "loss": loss.detach(),
                    "params": dict(hf_proj.named_parameters()),
                    "routed_experts": routed,
                }

            spec = ModelConformanceSpec(
                name="M3TwoPassRouteReplay",
                hf_checkpoint_env_var=_ENV_NAME,
                build_reduced_hf_twin=lambda _dir: (hf_runner, xt_model, make_samples),
                key_grad_probe_names=(("proj.weight", "weight"),),
                device="cpu",
            )
            _m3_default_worker(spec, Path(ckpt_dir))
            return xt_model

        # 1) 正例：自由路由前向在锁死容差内 + 路由对齐反向梯度在 0.10 内 -> 双阶段通过
        ok_model = _run_case(free_logit_bias=0.0, replay_grad_scale=1.0)
        assert [c[0] for c in ok_model.calls] == ["free", "replay", "free", "replay"]
        assert [c[1] for c in ok_model.calls] == [False, True, False, True]
        assert ok_model.calls[0][2] is None and ok_model.calls[1][2] is not None
        assert ok_model.calls[1][2].shape == (6, 2, 2) and ok_model.calls[3][2] is not None
        assert ok_model.calls[3][2].shape == (5, 2, 2)

        # 2) 反例 A：自由路由 Pass 1 logits 超出 M3_LOGITS_REL_L2_TOL 即使 Pass 2 精确匹配也必须失败
        try:
            _run_case(free_logit_bias=2.0, replay_grad_scale=1.0)
        except AssertionError as exc:
            assert "free-routing" in str(exc), str(exc)
        else:
            raise AssertionError("free-routing logits mismatch must fail M3 two-pass gate")

        # 3) 反例 B：Pass 1 通过但 Pass 2 路由对齐梯度超出 M3_GRAD_REL_L2_TOL 必须失败
        try:
            _run_case(free_logit_bias=0.0, replay_grad_scale=1.35)
        except AssertionError as exc:
            assert "probe grad" in str(exc), str(exc)
        else:
            raise AssertionError("route-aligned grad mismatch must fail M3 two-pass gate")
    finally:
        dist.destroy_process_group()


class TestM3MoERouteReplayGate:
    """M3 MoE 通用 HF 路由索引捕获与双阶段自由路由/路由对齐梯度门禁测试。"""

    def test_capture_hf_routed_experts_aligns_physical_layers_and_skips_dense(self) -> None:
        # _capture_hf_routed_experts 按物理 layer_idx 对齐多 MoE 层（含前导 Dense 层 L0），Dense 模型零挂钩返回 None
        # 示例:
        #   XT: L0 Dense, L1/L2 MoEFFN -> 捕获 shape=(T, 3, top_k), [:, 0, :]==0, [:, 1/2, :] 等于 HF L1/L2 索引
        #   XT: 全 Dense 模型          -> 上下文 yield None 且 HF 侧零 forward hook
        from tests.model._mounted_conformance import _capture_hf_routed_experts

        class _FakeLeafRouter(nn.Module):
            def __init__(self, top_k: int, indices: torch.Tensor) -> None:
                super().__init__()
                self.top_k = top_k
                self._indices = indices

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return x, torch.ones_like(self._indices, dtype=x.dtype), self._indices

        class _FakeMoeBlock(nn.Module):
            def __init__(self, top_k: int, indices: torch.Tensor) -> None:
                super().__init__()
                # 父容器同样声明 top_k，验证只挂接最底层路由模块而不重复捕获
                self.top_k = top_k
                self.gate = _FakeLeafRouter(top_k, indices)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                _, _, _ = self.gate(x)
                return x

        class _FakeHFModel(nn.Module):
            def __init__(self, idx_l1: torch.Tensor, idx_l2: torch.Tensor) -> None:
                super().__init__()
                self.model: Any = nn.Module()
                layer0 = nn.Module()
                layer0.mlp = nn.Linear(8, 8)
                layer1 = nn.Module()
                layer1.mlp = _FakeMoeBlock(top_k=2, indices=idx_l1)
                layer2 = nn.Module()
                layer2.mlp = _FakeMoeBlock(top_k=2, indices=idx_l2)
                self.model.layers = nn.ModuleList([layer0, layer1, layer2])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.model.layers[0].mlp(x)
                h = self.model.layers[1].mlp(h)
                return self.model.layers[2].mlp(h)

        idx_l1 = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=torch.int64)
        idx_l2 = torch.tensor([[3, 1], [0, 2], [1, 0], [2, 3]], dtype=torch.int32)
        hf_model = _FakeHFModel(idx_l1, idx_l2)

        cpu_op_cfg = OpBackendConfig(moe_permute="torch", group_gemm="torch")
        moe_cfg = MoEFFNConfig(hidden_size=8, moe_intermediate_size=8, n_routed_experts=4, num_experts_per_tok=2)
        xt_moe = nn.Module()
        xt_moe.layers = nn.ModuleList(
            [
                nn.Linear(8, 8),
                MoEFFN(config=moe_cfg, layer_idx=1, op_cfg=cpu_op_cfg),
                MoEFFN(config=moe_cfg, layer_idx=2, op_cfg=cpu_op_cfg),
            ]
        )

        x = torch.randn(4, 8)
        with _capture_hf_routed_experts(hf_model, cast(Any, xt_moe)) as get_routed:
            assert get_routed is not None
            assert len(hf_model.model.layers[1].mlp.gate._forward_hooks) == 1
            assert len(hf_model.model.layers[1].mlp._forward_hooks) == 0
            hf_model(x)
            routed = get_routed()

        # 退出上下文后所有 hook 已清理干净
        assert len(hf_model.model.layers[1].mlp.gate._forward_hooks) == 0
        assert len(hf_model.model.layers[2].mlp.gate._forward_hooks) == 0
        assert routed is not None and routed.shape == (4, 3, 2) and routed.dtype == torch.long
        assert routed.device.type == "cpu"
        assert torch.equal(routed[:, 0, :], torch.zeros((4, 2), dtype=torch.long))
        assert torch.equal(routed[:, 1, :], idx_l1.long())
        assert torch.equal(routed[:, 2, :], idx_l2.long())

        # Dense 模型无 MoEFFN 子模块：直接 yield None 且零 hook
        xt_dense = _TinyDenseModel()
        with _capture_hf_routed_experts(hf_model, cast(Any, xt_dense)) as dense_routed:
            assert dense_routed is None
            assert len(hf_model.model.layers[1].mlp.gate._forward_hooks) == 0

    def test_m3_two_pass_free_routing_and_route_aligned_grad_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 2-rank Gloo FSDP2 验证 M3 双阶段契约：Pass 1 无回放自由路由校 loss/logits，Pass 2 注入 HF 路由校梯度，任一超阈即报错
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
        (tmp_path / "config.json").write_text("{}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        mp.spawn(_m3_route_replay_worker, args=(port, str(tmp_path)), nprocs=2, join=True)


def _install_fake_spawn(
    monkeypatch: pytest.MonkeyPatch, gate_kind: str, fake_spawn: Callable[..., None]
) -> Callable[[], None]:
    if gate_kind == "model":
        spec: Any = ModelConformanceSpec(name="PortRetryProbe", hf_checkpoint_env_var="XTUNER_TEST_PORT_RETRY_HF_DIR")
        run_gate: Callable[..., None] = _run_distributed_gate
    else:
        spec = SyntheticModelConformanceSpec(
            name="PortRetryProbe",
            build_tiny_config=lambda: None,
            build_sample_inputs=lambda model: (None, None),
        )
        run_gate = _run_synthetic_distributed_gate
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(mp, "spawn", fake_spawn)
    return lambda: run_gate(spec, "sp")


class TestDistributedGatePortRetry:
    """分布式门禁 `_run_distributed_gate` 的 EADDRINUSE 有限重试与非端口异常立即上抛契约。"""

    @pytest.mark.parametrize("gate_kind", ["model", "synthetic"])
    @pytest.mark.parametrize(
        "err_msg",
        [
            "DistNetworkError: code: -98, name: EADDRINUSE, message: address already in use",
            "server socket failed to listen: Address already in use",
        ],
    )
    def test_run_distributed_gate_retries_eaddrinuse_with_fresh_port(
        self, gate_kind: str, err_msg: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # EADDRINUSE 或 address already in use（大小写不敏感）触发重新 bind(0) 换端口重试，子进程成功后立即返回
        calls: list[tuple[int, int, bool]] = []

        def fake_spawn(_fn: Any, args: tuple[Any, ...], nprocs: int, join: bool) -> None:
            calls.append((int(args[3]), nprocs, join))
            if len(calls) <= 2:
                raise mp.ProcessRaisedException(err_msg, 0, 4321)

        run = _install_fake_spawn(monkeypatch, gate_kind, fake_spawn)
        run()
        assert len(calls) == 3
        assert all(0 < port < 65536 and nprocs == 2 and join for port, nprocs, join in calls)
        assert _is_eaddrinuse(RuntimeError("EADDRINUSE"))
        assert not _is_eaddrinuse(RuntimeError("NCCL connection closed"))

    @pytest.mark.parametrize("gate_kind", ["model", "synthetic"])
    def test_run_distributed_gate_eaddrinuse_exhausts_five_attempts(
        self, gate_kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 子进程每次都以 EADDRINUSE 失败时，严格在第 5 次尝试后停止重试并原样上抛 ProcessRaisedException
        calls: list[int] = []

        def fake_spawn(_fn: Any, args: tuple[Any, ...], nprocs: int, join: bool) -> None:
            calls.append(int(args[3]))
            raise mp.ProcessRaisedException("DistNetworkError: EADDRINUSE address already in use", 0, 4321)

        run = _install_fake_spawn(monkeypatch, gate_kind, fake_spawn)
        with pytest.raises(mp.ProcessRaisedException, match="EADDRINUSE"):
            run()
        assert len(calls) == 5

    @pytest.mark.parametrize("gate_kind", ["model", "synthetic"])
    def test_run_distributed_gate_non_eaddrinuse_does_not_retry(
        self, gate_kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 非 EADDRINUSE 的子进程异常（如 OOM/NCCL 错误）不允许重试，首次失败即原样上抛
        calls: list[int] = []

        def fake_spawn(_fn: Any, args: tuple[Any, ...], nprocs: int, join: bool) -> None:
            calls.append(int(args[3]))
            raise mp.ProcessRaisedException("RuntimeError: CUDA out of memory in rank 0", 0, 4321)

        run = _install_fake_spawn(monkeypatch, gate_kind, fake_spawn)
        with pytest.raises(mp.ProcessRaisedException, match="CUDA out of memory"):
            run()
        assert len(calls) == 1
