"""Tier 1 ``SyntheticModelConformanceSuite`` 核心契约与
``default_dcp_roundtrip_check`` 公开行为测试（CPU/GPU 均可运行）。

- TestDefaultDCPRoundtrip
  - test_default_dcp_hook_roundtrip_and_pg_lifecycle  默认 I6 hook 在单进程 gloo 下保存/扰动/恢复参数并还原进程组状态
  - test_i6_suite_hook_contract  I6 默认显式不适用干净返回（零 SkipTest）、缺 hook 报 AssertionError、接入 default hook 后通过
  - test_default_dcp_hook_works_with_existing_process_group  外部已有进程组时默认 I6 hook 复用且结束后不销毁原进程组
- TestTinyQwen2ModelConformance
  - test_hf_roundtrip_and_weight_iterator_and_ac  在真实 tiny Qwen2Dense 上运行 M1、I2、I4 AC 与 FSDP2 卫生门禁（CPU 快速路径）
- TestProtocolDynamicCuSeqlensCompile
  - test_torch_eager_attn_dynamic_cu_fullgraph  TorchEagerAttnOp 在 mark_dynamic(cu, 0) 与 fullgraph=True 下编译无 ConstraintViolationError 且单/多文档数值一致
"""

from __future__ import annotations

import contextlib
import socket
from datetime import timedelta
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from xtuner._testing.model_conformance import default_dcp_roundtrip_check
from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSpec,
    SyntheticModelConformanceSuite,
)
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.ops.attn import TORCH_EAGER_ATTN
from xtuner.v1.ops.attn.torch_eager import TorchEagerAttnOp


@contextlib.contextmanager
def _save_hf_cpu_compat():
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


def _tiny_qwen2_cfg() -> Qwen2DenseConfig:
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
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qkv_bias=True,
            attn_impl="eager_attention",
        ),
        tie_word_embeddings=False,
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _build_qwen2() -> Any:
    torch.manual_seed(2026)
    model = _tiny_qwen2_cfg().build()
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                pos = torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape)
                p.copy_(torch.sin(pos * 0.137) * 0.2)
    return model


def _qwen2_samples(model: Any) -> tuple[SequenceContext, dict[str, Any]]:
    ids: Any = torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23]], dtype=torch.long)
    ctx: Any = SequenceContext.from_input_ids((ids,), device="cpu")
    ctx.position_ids = torch.arange(8).unsqueeze(0)
    labels = torch.tensor([[5, 7, 11, 13, 17, 19, 23, 29]], dtype=torch.long)
    lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
    kw = (
        lc.get("lm").loss_kwargs if isinstance(lc.get("lm"), object) and hasattr(lc.get("lm"), "loss_kwargs") else None
    )
    if kw is not None:
        for k, v in list(vars(kw).items()):
            if isinstance(v, torch.Tensor):
                setattr(kw, k, v.cpu())
    return ctx, lc


class TestDefaultDCPRoundtrip:
    """验证默认 ``default_dcp_roundtrip_check`` 的真实 DCP 落盘恢复与进程组生命周期契约。"""

    def test_default_dcp_hook_roundtrip_and_pg_lifecycle(self) -> None:
        # 在无进程组环境下运行默认 DCP hook，要求全部参数 bitwise 恢复且不遗留进程组
        assert not dist.is_initialized()
        spec = SyntheticModelConformanceSpec(
            name="Qwen2DCP",
            build_tiny_config=_build_qwen2,
            build_sample_inputs=_qwen2_samples,
            supports_dcp_roundtrip=True,
            dcp_check_fn=lambda s: default_dcp_roundtrip_check(cast(Any, s)),
        )
        default_dcp_roundtrip_check(cast(Any, spec))
        assert not dist.is_initialized(), "default_dcp_roundtrip_check leaked a process group"

    def test_default_dcp_hook_works_with_existing_process_group(self) -> None:
        # 外部已存在进程组时复用该进程组并在结束后保持其存活，由外部负责销毁
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        dist.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1, timeout=timedelta(seconds=60)
        )
        try:
            spec = SyntheticModelConformanceSpec(
                name="Qwen2DCPExistingPG",
                build_tiny_config=_build_qwen2,
                build_sample_inputs=_qwen2_samples,
            )
            default_dcp_roundtrip_check(cast(Any, spec))
            assert dist.is_initialized()
        finally:
            dist.destroy_process_group()

    def test_i6_suite_hook_contract(self) -> None:
        # Suite I6 入口在关闭时显式不适用干净返回（零 SkipTest）、开启缺 hook 时 AssertionError、接入 default hook 时真实执行通过
        base: dict[str, Any] = dict(
            name="I6Contract", build_tiny_config=_build_qwen2, build_sample_inputs=_qwen2_samples
        )
        suite_cls = type(
            "_I6Suite", (SyntheticModelConformanceSuite,), {"SPEC": SyntheticModelConformanceSpec(**base)}
        )
        assert getattr(suite_cls(), "test_dcp_save_load_roundtrip")() is None

        missing_cls = type(
            "_I6Missing",
            (SyntheticModelConformanceSuite,),
            {"SPEC": SyntheticModelConformanceSpec(**base, supports_dcp_roundtrip=True)},
        )
        with pytest.raises(AssertionError, match="dcp_check_fn"):
            missing_cls().test_dcp_save_load_roundtrip()

        ok_cls = type(
            "_I6OK",
            (SyntheticModelConformanceSuite,),
            {
                "SPEC": SyntheticModelConformanceSpec(
                    **base,
                    supports_dcp_roundtrip=True,
                    dcp_check_fn=lambda s: default_dcp_roundtrip_check(cast(Any, s)),
                )
            },
        )
        ok_cls().test_dcp_save_load_roundtrip()


class TestTinyQwen2ModelConformance:
    """在真实 tiny Qwen2Dense 上验证 M1/I2/I4 公开门禁。"""

    def test_hf_roundtrip_and_weight_iterator_and_ac(self) -> None:
        # 在 CPU 上运行 M1 字节级往返、I2 WeightIterator 桶导出及真实层栈重入 AC 梯度一致性
        spec = SyntheticModelConformanceSpec(
            name="Qwen2Core",
            build_tiny_config=_build_qwen2,
            build_sample_inputs=_qwen2_samples,
            device="cpu",
        )
        inst = type("_CoreSuite", (SyntheticModelConformanceSuite,), {"SPEC": spec})()
        inst.test_hf_save_load_byte_equal_roundtrip()
        inst.test_rl_weight_iterator_hf_parity()
        inst.test_activation_checkpointing_preserves_cross_layer_carry_grads()
        inst.test_fsdp2_non_dataclass_hygiene()


class TestProtocolDynamicCuSeqlensCompile:
    """验证 TorchEagerAttnOp 在动态 cu_seqlens 维标记下 fullgraph=True 编译不特化 cu 长度。"""

    def test_torch_eager_attn_dynamic_cu_fullgraph(self) -> None:
        # 同一编译函数连续处理单文档（cu numel=2）与多文档（cu numel>2）输入，结果与 eager 一致且无 ConstraintViolationError
        torch._dynamo.reset()

        def run_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
            return TORCH_EAGER_ATTN(
                q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=q.shape[2], max_seqlen_k=k.shape[2]
            )["raw_output"]

        compiled = torch.compile(run_attn, fullgraph=True, dynamic=True)
        for lens in ((12,), (4, 8), (1, 3, 8), (12,)):
            total = sum(lens)
            cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0)), dtype=torch.int32)
            torch._dynamo.mark_dynamic(cu, 0)
            q, k, v = torch.randn(1, 2, total, 16), torch.randn(1, 2, total, 16), torch.randn(1, 2, total, 16)
            eager = run_attn(q, k, v, cu)
            got = compiled(q, k, v, cu)
            torch.testing.assert_close(got, eager, rtol=1e-4, atol=1e-5)
            assert type(TORCH_EAGER_ATTN).__name__ == TorchEagerAttnOp.__name__
            assert isinstance(TORCH_EAGER_ATTN, TorchEagerAttnOp)
