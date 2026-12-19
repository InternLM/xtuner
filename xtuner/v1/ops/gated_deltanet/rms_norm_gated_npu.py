"""NPU fused gated RMSNorm for GatedDeltaNet.

One triton kernel pair (forward + backward) computes the whole
``normalized(x) * gamma * silu(gate)`` chain with fp32 internal arithmetic and
a single bf16 round per stored tensor, replacing the two-stage composite
(``npu_rms_norm`` into a bf16 ``normalized`` intermediate plus the silu-mul
tail). The kernel reproduces the rounding structure of the eager fp32
decomposition this module documents as its fallback semantics. The custom
first-order backward evaluates dx with the reference's two-cast autograd
face (each branch rounded to bf16 at its own cast node, one bf16 add) and
keeps dg/dgamma in fp32 with single output rounds; dgamma is reduced from
per-program fp32 partials by a deterministic torch sum (no atomics).
XTUNER_NPU_FUSED_GATED_NORM=1 (default) selects the fused branch;
the module's one-shot kernel self-test downgrades the whole class to the fp32
python fallback when the kernel fails to build or produce sane values. Both
launches replay through the shared compiled-kernel direct-launch cache
(``_direct_launch`` in ``xtuner.v1.ops._npu_kernels``).
"""

import os

import torch
import torch.nn.functional as F
import torch_npu  # type: ignore[import-untyped]
import triton
import triton.language as tl
from torch import nn
from torch.distributed.tensor import DTensor

from xtuner.v1.ops._npu_kernels import _direct_launch, _fused_device_ok


_FUSED_GATED_NORM = bool(int(os.environ.get("XTUNER_NPU_FUSED_GATED_NORM", "1")))

# Largest tile that fits the unified buffer at D=128 (BR=64 overflows it);
# more than 48 programs gain nothing at large row counts.
_GATED_NORM_BR = 32
_GATED_NORM_WARPS = 4
_GATED_NORM_MAX_PROGS = 48

_selftest_done = False
_selftest_ok = False


def gated_fused_ok() -> bool:
    """Run the one-shot self-test once and cache the verdict.

    A failure pins the python fp32 fallback for the process lifetime via the
    cached verdict; the env knob and this verdict must both allow the fused
    branch in ``forward``.
    """
    global _selftest_done, _selftest_ok
    if not _selftest_done:
        _selftest_done = True
        _selftest_ok = _gated_kernel_selftest()
    return _selftest_ok


def local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


_zero_gate_engaged = False
_gate_engaged = False


def zero_centered_fused_rms_norm_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    zero_centered_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Gated zero-centered RMSNorm on the fused triton path.

    Computes ``gamma = zero_centered_weight + 1`` (the checkpoint's
    zero-centered convention) and ``normalized(x) * gamma * silu(gate)`` in
    one triton kernel pair: fp32 internal arithmetic, with the forward
    rounding the ``normalized * gamma`` product to the stored dtype
    in-register before the fp32 gate product (the reference chain's exact
    rounding structure: ``out_norm`` face, then the fp32 silu-mul) and the
    backward keeping a single bf16 round per stored tensor. Operands the
    fused gate rejects -- non-NPU-resident tensors, non-bf16 ``x``/``gate``,
    non-contiguous tensors, a last dimension that is not a power of two in
    [8, 128], or an empty batch -- take the eager fp32 decomposition below,
    whose rounding structure the fused path reproduces.
    ``XTUNER_NPU_FUSED_GATED_NORM=0`` and a failing one-shot kernel
    self-test downgrade the whole path to that decomposition.

    Args:
        x (torch.Tensor): Input normalized over the last dimension, bf16.
        gate (torch.Tensor): Gate tensor, same shape as ``x``.
        zero_centered_weight (torch.Tensor): Zero-centered gamma sized to the
            last dimension; a DTensor is localized first.
        eps (float): RMSNorm epsilon.

    Returns:
        torch.Tensor: Gated normalized output, same shape and dtype as ``x``.
    """
    global _zero_gate_engaged
    # The +1 rounds in the weight's own dtype before the fp32 upcast, so the
    # fused arm sees the same rounded gamma the eager face computes.
    gamma = (local(zero_centered_weight) + 1.0).float()
    if _FUSED_GATED_NORM and gated_fused_ok() and _gated_rms_norm_ok(x, gate, gamma):
        if not _zero_gate_engaged:
            _zero_gate_engaged = True
            print("[rms_norm_gated] zero-centered fused gate engaged (triton fp32)", flush=True)
        return _GatedRmsNormFn.apply(x, gate, gamma, eps)
    return _gated_rms_norm_fallback(x, gate, gamma, eps)


class RMSNormGated(nn.Module):
    """Gated RMSNorm with a silu-activated gate.

    Computes ``normalized(x) * weight * silu(g)`` with fp32 internal
    arithmetic and a single round to ``x.dtype`` at the output, forward and
    backward alike. On NPU, operands passing the fused gate (NPU-resident
    bf16, contiguous, power-of-two width in [8, 128]) run the whole chain in
    one triton kernel pair; everything else takes the eager fp32 decomposition.

    Args:
        hidden_size (int): Width of the last dimension of ``x``.
        eps (float): RMSNorm epsilon. Defaults to 1e-6.
        activation (str): Gate activation; only "silu"/"swish" is supported.
        **kwargs (Any): Ignored; accepted for fla-interface compatibility.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu", **kwargs) -> None:
        super().__init__()
        if activation not in ("silu", "swish"):
            raise ValueError("unsupported gated norm activation")
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.bias = None
        self.eps = eps

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        global _gate_engaged
        gamma = local(self.weight)
        if _FUSED_GATED_NORM and gated_fused_ok() and _gated_rms_norm_ok(x, g, gamma):
            if not _gate_engaged:
                _gate_engaged = True
                print("[rms_norm_gated] fused gate engaged (triton fp32)", flush=True)
            return _GatedRmsNormFn.apply(x, g, gamma, self.eps)
        return _gated_rms_norm_fallback(x, g, gamma, self.eps)


def _gated_kernel_selftest() -> bool:
    # The selftest trains a reference graph inside a plain forward. Under a
    # non-reentrant checkpoint's saved-tensor Holders its backward would
    # unpack into the enclosing region's recompute_fn instead of the
    # selftest's own graph. Identity hooks shadow the ambient ones so the
    # selftest stays self-contained wherever it first fires.
    with torch.autograd.graph.saved_tensors_hooks(pack_hook=lambda t: t, unpack_hook=lambda t: t):
        return _gated_kernel_selftest_inner()


def _gated_kernel_selftest_inner() -> bool:
    """Probe the triton kernel pair the fused branch rests on."""
    try:
        if not torch_npu.npu.is_available():
            return False
        # The first fused call in a process can happen under torch.no_grad();
        # the probe must build its graph regardless, or it would misread that
        # as a kernel failure and pin the fallback for the process lifetime.
        with torch.enable_grad():
            dev = f"npu:{os.environ.get('LOCAL_RANK', '0')}"
            # Private generator: reseeding the process-global RNG at model
            # import would discard the configured seed for later consumers.
            gen = torch.Generator(device=dev).manual_seed(0)
            # 100 rows leave a masked tail, so the probe covers it.
            x = torch.randn(100, 128, device=dev, dtype=torch.bfloat16, generator=gen).requires_grad_()
            g = torch.randn(100, 128, device=dev, dtype=torch.bfloat16, generator=gen).requires_grad_()
            w = (torch.randn(128, device=dev, dtype=torch.float32, generator=gen) * 0.1 + 1.0).requires_grad_()
            y = _GatedRmsNormFn.apply(x, g, w, 1e-6)
            gx, gg, gw = torch.autograd.grad(y.float().sum(), (x, g, w))
            x2 = x.detach().clone().requires_grad_()
            g2 = g.detach().clone().requires_grad_()
            w2 = w.detach().clone().requires_grad_()
            ref = _gated_rms_norm_fallback(x2, g2, w2, 1e-6)
            r_gx, r_gg, r_gw = torch.autograd.grad(ref.float().sum(), (x2, g2, w2))

            def _maxerr(a: torch.Tensor, b: torch.Tensor) -> float:
                return (a.float() - b.float()).abs().max().item()

            assert torch.allclose(y, ref, rtol=2e-2, atol=2e-2), f"y maxerr={_maxerr(y, ref):.4e}"
            assert torch.allclose(gg, r_gg, rtol=2e-2, atol=2e-2), f"gg maxerr={_maxerr(gg, r_gg):.4e}"
            assert torch.allclose(gw, r_gw, rtol=2e-2, atol=2e-2), f"gw maxerr={_maxerr(gw, r_gw):.4e}"
            # dx carries the reference's two-cast autograd face, so the
            # kernel must match it bitwise; the parity suite pins this at
            # production shapes as well.
            assert torch.equal(gx, r_gx), f"gx bitwise mismatch (maxerr={_maxerr(gx, r_gx):.4e})"
            return True
    except Exception as exc:
        print(
            f"[rms_norm_gated] fused kernel self-test failed ({exc}); python fallback",
            flush=True,
        )
        return False


def _gated_rms_norm_ok(x: torch.Tensor, gate: torch.Tensor, gamma: torch.Tensor) -> bool:
    if x.dim() == 0:
        return False
    d = x.shape[-1]
    # _fused_device_ok per operand: a CPU-resident tensor must take the eager
    # fallback, not reach the triton NPU launcher with a host pointer.
    return (
        _fused_device_ok(x)
        and _fused_device_ok(gate)
        and _fused_device_ok(gamma)
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.shape == gate.shape
        and x.is_contiguous()
        and gate.is_contiguous()
        and gamma.dtype == torch.float32
        and gamma.dim() == 1
        and gamma.numel() == d
        and gamma.is_contiguous()
        and x.numel() > 0
        and 8 <= d <= 128
        and d & (d - 1) == 0
    )


def _gated_rms_norm_fallback(
    x: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Two independent x.float() casts, expression-for-expression the reference
    # chain: autograd rounds each grad branch at its own cast node and sums
    # them with one bf16 round, which the fused backward reproduces
    # in-register. The reference chain also rounds normalized*gamma to the
    # stored dtype (the out_norm face) before the fp32 gate product; the fused
    # forward mirrors that round.
    normalized = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * gamma).to(x.dtype)
    return (normalized.float() * F.silu(gate.float())).to(x.dtype)


class _GatedRmsNormFn(torch.autograd.Function):
    """Fused ``normalized(x) * gamma * silu(g)`` for the gated RMSNorm faces.

    One triton kernel per direction carries the whole chain in fp32, with the
    forward rounding the ``normalized * gamma`` intermediate to the stored
    dtype in-register before the fp32 gate product (the reference chain's
    ``out_norm``-face rounding). The backward dx mirrors the reference's
    two-cast autograd face -- the product path and the mean/square path each
    round to bf16 at their own cast node, then one bf16 add -- while ``dg``
    uses the vendor SiluGrad association as in fused_swiglu with a single
    bf16 round (the eager chain's face differs on a disclosed ~3e-6-fraction
    at 1 ulp -- BiSheng's fma uplift of mul(X, 1+Y) keeps vendor bitwise
    unreachable) and dgamma
    is accumulated as per-program fp32 partials reduced by a deterministic
    ``sum(0)``. Double backward is supported: under ``create_graph=True`` the
    backward delegates to the reference eager face, whose graph autograd can
    differentiate again (arbitrary order) with every order matching the
    reference by construction.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        d = x.shape[-1]
        m = x.numel() // d
        out = torch.empty_like(x)
        rstd = torch.empty(m, dtype=torch.float32, device=x.device)
        nprogs = min(_GATED_NORM_MAX_PROGS, triton.cdiv(m, _GATED_NORM_BR))
        _direct_launch(
            _gated_rms_norm_fwd_kernel,
            "gated_norm_fwd",
            nprogs,
            x,
            g,
            w,
            out,
            rstd,
            m,
            eps,
            D=d,
            BR=_GATED_NORM_BR,
            num_warps=_GATED_NORM_WARPS,
        )
        ctx.save_for_backward(x, g, w, rstd)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        x, g, w, rstd = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        if not (need_dx or need_dg or need_dw):
            return None, None, None, None
        if torch.is_grad_enabled():
            # Double backward: delegate to the reference eager face -- it IS
            # the chain autograd must differentiate, so every order matches
            # the reference by construction.  A hand-built first-order form
            # cannot reproduce the vendor backward-of-backward formulas
            # (rsqrt/pow) bitwise, and create_graph is not a training path.
            outs = _gated_rms_norm_fallback(x, g, w, ctx.eps)
            inputs: list[torch.Tensor] = []
            slots: list[int] = []
            for tensor, need, slot in ((x, need_dx, 0), (g, need_dg, 1), (w, need_dw, 2)):
                if need:
                    inputs.append(tensor)
                    slots.append(slot)
            grads = torch.autograd.grad(outs, inputs, dy, create_graph=True, allow_unused=True)
            results: list[torch.Tensor | None] = [None, None, None, None]
            for slot, grad in zip(slots, grads):
                results[slot] = grad
            return results[0], results[1], results[2], None
        d = x.shape[-1]
        m = x.numel() // d
        dx = torch.empty_like(x)
        dg = torch.empty_like(g)
        nprogs = min(_GATED_NORM_MAX_PROGS, triton.cdiv(m, _GATED_NORM_BR))
        dw_part = torch.empty(nprogs, d, dtype=torch.float32, device=x.device)
        _direct_launch(
            _gated_rms_norm_bwd_kernel,
            "gated_norm_bwd",
            nprogs,
            x,
            g,
            w,
            rstd,
            dy.contiguous(),
            dx,
            dg,
            dw_part,
            m,
            D=d,
            BR=_GATED_NORM_BR,
            num_warps=_GATED_NORM_WARPS,
        )
        return (
            dx if need_dx else None,
            dg if need_dg else None,
            dw_part.sum(0) if need_dw else None,
            None,
        )


@triton.jit(do_not_specialize=["M"])
def _gated_rms_norm_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    o_ptr,
    rstd_ptr,
    M,
    eps,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    c_off = tl.arange(0, D)
    w = tl.load(w_ptr + c_off).to(tl.float32)
    for t in range(pid, tl.cdiv(M, BR), nprogs):
        rows = t * BR + r_off
        rmask = rows < M
        r64 = rows[:, None].to(tl.int64)
        x = tl.load(x_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(g_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
        n = x * rstd[:, None]
        # Round normalized*gamma to the stored dtype in-register (the
        # reference chain's out_norm face) before the fp32 gate product.
        nw = (n * w[None, :]).to(o_ptr.dtype.element_ty).to(tl.float32)
        s = g * tl.sigmoid(g)
        y = nw * s
        tl.store(o_ptr + r64 * D + c_off[None, :], y.to(o_ptr.dtype.element_ty), mask=rmask[:, None])
        tl.store(rstd_ptr + rows, rstd, mask=rmask)


@triton.jit(do_not_specialize=["M"])
def _gated_rms_norm_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dg_ptr,
    dw_ptr,
    M,
    D: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    c_off = tl.arange(0, D)
    w = tl.load(w_ptr + c_off).to(tl.float32)
    acc_w = tl.zeros((D,), tl.float32)
    for t in range(pid, tl.cdiv(M, BR), nprogs):
        rows = t * BR + r_off
        rmask = rows < M
        r64 = rows[:, None].to(tl.int64)
        x = tl.load(x_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(g_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
        sig = tl.sigmoid(g)
        s = g * sig
        n = x * rstd[:, None]
        # The gate gradient sees the rounded n*w (the forward's out_norm-face
        # round); dy*s is rounded to the stored dtype at the cast node before
        # the norm-backward chain and dgamma.
        t2 = (n * w[None, :]).to(dx_ptr.dtype.element_ty).to(tl.float32)
        ds = dy * t2
        # Vendor SiluGrad association, as in fused_swiglu: the derivative
        # factor rounds at g*(1-sig), at 1 + that, and at sig * that, and ds
        # multiplies last. BiSheng uplifts every mul(X, 1+Y) into a
        # single-rounding fma no matter how the source separates the
        # operands, so the compiled face keeps one rounding fewer than the
        # eager chain and vendor bitwise is unreachable.
        df1 = g * (1.0 - sig)
        df2 = 1.0 + df1
        df3 = sig * df2
        dg = ds * df3
        dt2 = (dy * s).to(dx_ptr.dtype.element_ty).to(tl.float32)
        dn = dt2 * w[None, :]
        acc_w += tl.sum(dt2 * n, 0)
        b_dot = tl.sum(dn * x, 1)
        r3 = (rstd * rstd) * rstd
        # Bitwise face of the eager autograd chain: the norm input feeds two
        # independent x.float() casts, so each grad branch rounds to bf16 at
        # its own cast node and the leaves add them with one bf16 round.
        # Branch A is the product path, branch B the mean/square path; the
        # square backward's x factor is the aclnn pow(1) face (exp/log with
        # the sign re-applied), not the identity. The pow(1) replication
        # costs roughly a fifth of the backward kernel; a plain ``x`` factor
        # is faster but no longer matches the reference face bitwise, so it
        # is not used.
        da = (b_dot * r3) * -0.5
        dsq2 = (da / D) * 2.0
        e = tl.exp(tl.log(tl.abs(x)))
        p1 = tl.where(x >= 0, e, -e)
        dxa = (dn * rstd[:, None]).to(tl.bfloat16)
        dxb = (dsq2[:, None] * p1).to(tl.bfloat16)
        dx = dxa + dxb
        tl.store(dx_ptr + r64 * D + c_off[None, :], dx.to(dx_ptr.dtype.element_ty), mask=rmask[:, None])
        tl.store(dg_ptr + r64 * D + c_off[None, :], dg.to(dg_ptr.dtype.element_ty), mask=rmask[:, None])
    tl.store(dw_ptr + pid * D + c_off, acc_w)
