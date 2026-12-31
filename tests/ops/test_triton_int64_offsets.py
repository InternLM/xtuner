import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dequant_module():
    try:
        from xtuner.v1.float8.triton_kernels import per_block_dequant_gemm as mod

        return mod
    except ImportError:
        return _load_module(
            "xtuner_test_per_block_dequant_gemm",
            "xtuner/v1/float8/triton_kernels/per_block_dequant_gemm.py",
        )


def _load_rotary_module():
    try:
        from xtuner.model.modules.dispatch.triton_kernels import rotary as mod

        return mod
    except ImportError:
        # Fallback when optional training dependencies (e.g. mmengine) are absent.
        if "xtuner.utils.device" not in sys.modules:
            sys.modules.setdefault("xtuner", types.ModuleType("xtuner"))
            sys.modules.setdefault("xtuner.utils", types.ModuleType("xtuner.utils"))
            dev_mod = types.ModuleType("xtuner.utils.device")
            dev_mod.get_torch_device = lambda: torch.cuda
            sys.modules["xtuner.utils.device"] = dev_mod
        return _load_module(
            "xtuner_test_rotary",
            "xtuner/model/modules/dispatch/triton_kernels/rotary.py",
        )


def _require_cuda_mem_gib(min_gib: float) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_gib * (1024**3):
        pytest.skip(f"Requires at least {min_gib:.1f} GiB free GPU memory")


def test_per_block_dequant_gemm_int64_offsets():
    """Regression for #2456: M * N > 2^31 - 1 must not overflow signed int32 pointer offsets."""
    _require_cuda_mem_gib(8.0)
    mod = _load_dequant_module()

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        M, N = 131073 * 128, 128  # 2,147,500,032 > 2^31 - 1
        x = torch.ones((M, N), dtype=torch.int8, device="cuda")
        x[-1, :] = 3
        s = torch.full((M // 128, N // 128), 2.0, dtype=torch.float32, device="cuda")
        s[-1, 0] = 2.5

        y = mod.per_block_dequant_gemm(x, s, block_size=128)
        torch.cuda.synchronize()

        assert torch.equal(y[0, :4], torch.full((4,), 2.0, dtype=torch.bfloat16, device="cuda"))
        assert torch.equal(y[-1, :4], torch.full((4,), 7.5, dtype=torch.bfloat16, device="cuda"))
    finally:
        torch.set_default_dtype(prev_dtype)
        torch.cuda.empty_cache()


@pytest.mark.parametrize("interleaved", [False, True])
def test_rotary_kernel_int64_offsets_non_varlen(interleaved: bool):
    """Regression for #2456: non-varlen rotary_kernel with > 2^31 element offset."""
    _require_cuda_mem_gib(6.0)
    mod = _load_rotary_module()

    batch, seqlen, nheads, headdim = 32769, 1024, 1, 64  # 2,147,549,184 > 2^31 - 1
    x = torch.ones((batch, seqlen, nheads, headdim), dtype=torch.float16, device="cuda")
    if not interleaved:
        x[-1, -1, 0, :32] = 2.0
        x[-1, -1, 0, 32:] = 3.0
    else:
        x[-1, -1, 0, 0::2] = 4.0
        x[-1, -1, 0, 1::2] = 5.0
    cos = torch.zeros((seqlen, headdim), dtype=torch.float16, device="cuda")
    sin = torch.ones((seqlen, headdim), dtype=torch.float16, device="cuda")

    out = mod.apply_rotary(x, cos, sin, interleaved=interleaved, inplace=True)
    torch.cuda.synchronize()

    if not interleaved:
        assert torch.allclose(out[-1, -1, 0, :32], torch.full((32,), -3.0, dtype=torch.float16, device="cuda"))
        assert torch.allclose(out[-1, -1, 0, 32:], torch.full((32,), 2.0, dtype=torch.float16, device="cuda"))
    else:
        assert torch.allclose(out[-1, -1, 0, 0::2], torch.full((32,), -5.0, dtype=torch.float16, device="cuda"))
        assert torch.allclose(out[-1, -1, 0, 1::2], torch.full((32,), 4.0, dtype=torch.float16, device="cuda"))
    del x, out, cos, sin
    torch.cuda.empty_cache()


def test_rotary_kernel_int64_offsets_varlen():
    """Regression for #2456: varlen rotary_kernel with int32 cu_seqlens and start_idx * stride >= 2^31."""
    _require_cuda_mem_gib(6.0)
    mod = _load_rotary_module()

    chunk, n_seqs = 2048, 16385  # 16384 * 2048 * 64 = 2^31
    total_seqlen = n_seqs * chunk
    x = torch.ones((total_seqlen, 1, 64), dtype=torch.float16, device="cuda")
    x[-1, 0, :32] = 6.0
    x[-1, 0, 32:] = 7.0
    cu_seqlens = torch.arange(0, total_seqlen + 1, chunk, dtype=torch.int32, device="cuda")
    cos = torch.zeros((chunk, 64), dtype=torch.float16, device="cuda")
    sin = torch.ones((chunk, 64), dtype=torch.float16, device="cuda")

    out = mod.apply_rotary(x, cos, sin, cu_seqlens=cu_seqlens, max_seqlen=chunk, interleaved=False, inplace=True)
    torch.cuda.synchronize()

    assert torch.allclose(out[-1, 0, :32], torch.full((32,), -7.0, dtype=torch.float16, device="cuda"))
    assert torch.allclose(out[-1, 0, 32:], torch.full((32,), 6.0, dtype=torch.float16, device="cuda"))
    del x, out, cu_seqlens, cos, sin
    torch.cuda.empty_cache()
