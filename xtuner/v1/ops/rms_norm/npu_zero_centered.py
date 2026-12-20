"""Zero-centered RMSNorm NPU arm (fused triton kernel pair, two backward
faces).

The forward is shared: ``rsqrt(mean(x^2) + eps)`` in fp32, the ``(weight + 1)``
gamma add rounded in the weight's dtype before the fp32 upcast (the eager
``effective_weight`` order), and a single bf16 round at the output. The
backward carries two faces:

- the **1-round face** (default) keeps both grad branches in fp32 and rounds
  their sum once. At every admitted width it is bitwise-equal to the ATen
  ``F.rms_norm`` composite -- forward and gx, measured on every admitted row
  scale -- so the fused arm and the native composite are one numeric face,
  and it is also the more accurate one against an fp64 oracle.
- the **2-round face** (``two_round=True``) rounds each grad branch to bf16
  before one bf16 add, reproducing the eager two-upcast expression
  (``eager_zero_rms_norm``) bit-for-bit at every width, for call sites that
  want the legacy face.

Two earlier arms bracket the pair:

- the vendor ``npu_rms_norm`` kernel is fast but computes the gamma add in
  fp32, rounding ~27% of elements 1 ulp off the eager chain;
- the ATen ``F.rms_norm`` composite decomposes into several kernels, several
  times slower than the vendor op at production shapes, which regressed the
  fused-all-on step time when it replaced the vendor arm.

This kernel keeps the vendor's single-pass speed. Both launches replay
through the shared compiled-kernel direct-launch cache (``_direct_launch``
in ``xtuner.v1.ops._npu_kernels``). A one-shot self-test probes both faces at every admitted width
and downgrades the arm to the eager torch expression when the kernel fails
to build or produce sane values; the disengaged fallback mirrors the
effective face so a downgraded process keeps the same numeric contract.

Width 1536 carries its own row-reduction face: aclnnMean scales every
element by fp32(1/D) *before* reducing, and aclnn's 1536-wide reduce
lane-accumulates three 512-wide vector chunks left-assoc before one
512-lane tree, so neither a padded 2048-lane tree nor a post-reduce
``/ D`` reproduces the reference mean bitwise. The backward row dot is a
plain sum and follows the same lane-accumulate structure, while the mean's
own backward divides for real. Rows are addressed through one runtime
stride, so a last-dim slice view (the MLA ``kv_norm`` input split out of a
fused kv projection) engages the fused arm without a contiguity copy.
"""

import os

import torch
import triton
import triton.language as tl
from torch.distributed.tensor import DTensor

from xtuner.v1.ops._npu_kernels import _direct_launch, _fused_device_ok
from xtuner.v1.ops.rms_norm.native_backward import rms_norm_native_backward


# UB budget (BiSheng multi-buffering): forward costs ~100 bits per row
# element, backward ~184, plus ~80 bits per column for the D-sized
# weight/gamma buffers; the tile must fit 1572864 bits. D=8192 fits no
# backward tile and is not fused. Width 1536 holds three 512-wide chunk
# tiles with no padded lanes. The backward costs more per element at small
# widths (~220 bits at 512, measured by the compile-time UB check), so its
# BR is capped there: BR=16 at D=512 overflows UB.
_ZC_NORM_BR_BY_D = {512: 16, 1024: 8, 1536: 8, 2048: 4, 4096: 2}
_ZC_NORM_BWD_BR_BY_D = {512: 8, 1024: 4, 1536: 4, 2048: 2, 4096: 1}
_ZC_NORM_WARPS_BY_D = {512: 8, 1024: 8, 1536: 4, 2048: 8, 4096: 8}
_ZC_NORM_MAX_PROGS = 128
_selftest_done = False
_selftest_ok = False

_zc_engaged = False


def local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def _zc_rows_view_ok(x: torch.Tensor) -> bool:
    # The kernels address rows through a single runtime stride, so the input
    # must flatten to (rows, D) as a view: unit-strided last dim and
    # row-major consistent leading dims. A last-dim slice of a contiguous
    # tensor qualifies; a transposed layout does not.
    if x.stride(-1) != 1:
        return False
    for i in range(x.dim() - 2):
        if x.stride(i) != x.stride(i + 1) * x.shape[i + 1]:
            return False
    return True


def _zc_row_stride(x: torch.Tensor, d: int) -> int:
    return x.stride(-2) if x.dim() >= 2 else d


def npu_zero_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6, *, two_round: bool = False
) -> torch.Tensor:
    """Zero-centered RMSNorm on the fused triton pair.

    Args:
        x (torch.Tensor): Input activations (last dim is the norm width).
        weight (torch.Tensor): Zero-centered scale; the effective gamma is
            ``weight + 1`` rounded in the weight's dtype.
        epsilon (float): Epsilon added to the mean square.
        two_round (bool): Select the backward face. The default 1-round face
            keeps both grad branches in fp32 and rounds their sum once: it
            matches the ``F.rms_norm`` composite bitwise at every admitted
            width. ``two_round=True`` selects the legacy face that
            reproduces the eager two-upcast expression
            (``eager_zero_rms_norm``) bitwise at every width.

    Returns:
        torch.Tensor: Normalized activations with the input shape and dtype.
    """
    w = local(weight)
    if rmsnorm_fused_ok() and _zc_rms_norm_ok(x, w):
        global _zc_engaged
        if not _zc_engaged:
            _zc_engaged = True
            print("[rms_norm] zc fused triton engaged (fwd+bwd)", flush=True)
        return _ZeroCenteredRmsNormFn.apply(x, w, epsilon, two_round)
    # The disengaged arm mirrors the selected face so a process pinned to
    # the eager fallback keeps the same numeric contract as the engaged
    # kernel: the default falls to the F.rms_norm composite (bitwise-equal
    # to the 1-round backward at every admitted width, measured),
    # ``two_round=True`` keeps the two-upcast expression the module has
    # always used.
    if not two_round and x.dtype == torch.bfloat16:
        return rms_norm_native_backward(x, w + 1.0, epsilon)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon)
    return (normalized * (w + 1.0).float()).to(x.dtype)


def _zc_rms_norm_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    if x.dim() == 0:
        return False
    # A DTensor input keeps the eager expression, which raises the clear
    # mixed-placement dispatch error; the stride probe below would carry the
    # DTensor into the triton launch and die as an NPU device error.
    if isinstance(x, DTensor):
        return False
    d = x.shape[-1]
    return (
        _fused_device_ok(x)
        and _fused_device_ok(w)
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and _zc_rows_view_ok(x)
        and w.dim() == 1
        and w.numel() == d
        and w.is_contiguous()
        and x.numel() > 0
        and d in _ZC_NORM_BR_BY_D
        and d in _ZC_NORM_BWD_BR_BY_D
    )


def _zc_kernel_selftest() -> bool:
    # The inner probe re-checks torch_npu availability; the wrapper only adds
    # the identity-hooks scope (see its docstring rationale) and the verdict
    # downgrade.
    try:
        # The selftest trains reference graphs inside a plain forward. Under a
        # non-reentrant checkpoint's saved-tensor Holders its backward would
        # unpack into the enclosing region's recompute_fn instead of the
        # selftest's own graph. Identity hooks shadow the ambient ones so the
        # selftest stays self-contained wherever it first fires.
        with torch.autograd.graph.saved_tensors_hooks(pack_hook=lambda t: t, unpack_hook=lambda t: t):
            return _zc_kernel_selftest_inner()
    except Exception as exc:
        print(f"[rms_norm] zc fused kernel self-test failed ({exc}); eager expression", flush=True)
        return False


def _zc_kernel_selftest_inner() -> bool:
    try:
        import torch_npu  # type: ignore[import-untyped]

        if not torch_npu.npu.is_available():
            return False
        # The first fused call in a process can happen under torch.no_grad();
        # the probe must build its graph regardless, or it would misread that
        # as a kernel failure and pin the eager fallback for the lifetime.
        with torch.enable_grad():
            dev = f"npu:{os.environ.get('LOCAL_RANK', '0')}"
            gen = torch.Generator(device=dev).manual_seed(0)

            def _maxerr(a: torch.Tensor, b: torch.Tensor) -> float:
                return (a.float() - b.float()).abs().max().item()

            # Reference face per selected backward face: the two-upcast
            # module expression for the 2-round face, the single-cast
            # expression for the 1-round face (bitwise-equal to the ATen
            # F.rms_norm composite on NPU, measured at every width).
            def _ref(x2: torch.Tensor, w2: torch.Tensor, two_round: bool) -> torch.Tensor:
                if two_round:
                    return (
                        x2.float()
                        * torch.rsqrt(x2.float().square().mean(-1, keepdim=True) + 1e-6)
                        * (w2 + 1.0).float()
                    ).to(x2.dtype)
                xf = x2.float()
                normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
                return (normalized * (w2 + 1.0).float()).to(x2.dtype)

            # Probe every admitted width and BOTH face flags so a compile
            # regression on one tile shape or face downgrades the arm to the
            # eager fallback instead of failing at the first production call.
            # M=101 leaves a masked tail at every admitted forward/backward BR.
            def _probe(x: torch.Tensor, w: torch.Tensor, two_round: bool) -> None:
                x2 = x.detach().clone().requires_grad_()
                w2 = w.detach().clone().requires_grad_()
                ref = _ref(x2, w2, two_round)
                r_gx, r_gw = torch.autograd.grad(ref.float().sum(), (x2, w2))
                y = _ZeroCenteredRmsNormFn.apply(x, w, 1e-6, two_round)
                gx, gw = torch.autograd.grad(y.float().sum(), (x, w))
                assert torch.equal(y, ref), f"y bitwise mismatch (maxerr={_maxerr(y, ref):.4e})"
                assert torch.equal(gx, r_gx), f"gx bitwise mismatch (maxerr={_maxerr(gx, r_gx):.4e})"
                assert torch.allclose(gw, r_gw, rtol=1e-1, atol=1e-1), f"gw maxerr={_maxerr(gw, r_gw):.4e}"

            def _probe_pruned(x: torch.Tensor, w: torch.Tensor, two_round: bool) -> None:
                x2 = x.detach().clone().requires_grad_()
                w2 = w.detach().clone().requires_grad_()
                ref = _ref(x2, w2, two_round)
                r_gx, r_gw = torch.autograd.grad(ref.float().sum(), (x2, w2))
                # Frozen input compiles the dw-only pruned binary, frozen
                # weight the dx-only one; a pruned-direction compile failure
                # must downgrade the arm here instead of surfacing as a hard
                # error at the first pruned call site.
                y_dw = _ZeroCenteredRmsNormFn.apply(x.detach(), w, 1e-6, two_round)
                (gw1,) = torch.autograd.grad(y_dw.float().sum(), w)
                assert torch.allclose(gw1, r_gw, rtol=1e-1, atol=1e-1), f"dw-only gw maxerr={_maxerr(gw1, r_gw):.4e}"
                y_dx = _ZeroCenteredRmsNormFn.apply(x, w.detach(), 1e-6, two_round)
                (gx1,) = torch.autograd.grad(y_dx.float().sum(), x)
                assert torch.equal(gx1, r_gx), f"dx-only gx bitwise mismatch (maxerr={_maxerr(gx1, r_gx):.4e})"

            for d in sorted(_ZC_NORM_BR_BY_D):
                x = torch.randn(101, d, device=dev, dtype=torch.bfloat16, generator=gen).requires_grad_()
                w = (
                    (torch.randn(d, device=dev, dtype=torch.float32, generator=gen) * 0.1)
                    .to(torch.bfloat16)
                    .requires_grad_()
                )
                for two_round in (False, True):
                    _probe(x, w, two_round)
                    _probe_pruned(x, w, two_round)
            # Production row counts and the kv_norm slice layout: the first
            # 1536 tile attempt passed the M=101 seed-0 probe while failing
            # at 8192 rows, so the self-test also pins the production row
            # scale and a row stride wider than the norm width, on both the
            # 2-round-only widths and a 1-round width.
            for m_rows, d in ((8192, 512), (8192, 1536), (8192, 2048), (8192, 4096)):
                x = torch.randn(m_rows, d, device=dev, dtype=torch.bfloat16, generator=gen).requires_grad_()
                w = (
                    (torch.randn(d, device=dev, dtype=torch.float32, generator=gen) * 0.1)
                    .to(torch.bfloat16)
                    .requires_grad_()
                )
                _probe(x, w, False)
                _probe(x, w, True)
            base = torch.randn(8192, 512 + 64, device=dev, dtype=torch.bfloat16, generator=gen)
            x = base[..., :512].requires_grad_()
            w = (
                (torch.randn(512, device=dev, dtype=torch.float32, generator=gen) * 0.1)
                .to(torch.bfloat16)
                .requires_grad_()
            )
            _probe(x, w, False)
            return True
    except Exception as exc:
        print(f"[rms_norm] zc fused kernel self-test failed ({exc}); eager expression", flush=True)
        return False


def rmsnorm_fused_ok() -> bool:
    """Run the one-shot kernel self-test once and cache the verdict.

    A failure pins the eager torch expression for the process lifetime via
    the cached verdict.

    Returns:
        bool: Whether the fused triton kernel pair passed the self-test.
    """
    global _selftest_done, _selftest_ok
    if not _selftest_done:
        _selftest_done = True
        _selftest_ok = _zc_kernel_selftest()
    return _selftest_ok


class _ZeroCenteredRmsNormFn(torch.autograd.Function):
    """Fused ``normalized(x) * (w + 1)`` for the zero-centered RMSNorm faces.

    One triton kernel per direction carries the chain in fp32. The forward
    is face-independent (a single bf16 round at the output). The backward
    has two faces selected by ``two_round``:

    - **1-round** (default): the two independent grad branches -- the
      product path ``(dy * gamma) * rstd`` and the mean/square path
      ``(2 * (dot * rstd^3 * -0.5) / D) * x.pow(1)`` -- stay in fp32 and
      their sum rounds once. At widths 1024/2048/4096 this face is
      bitwise-equal to the ATen ``F.rms_norm`` composite, forward and
      backward, on every admitted row scale.
    - **2-round**: each branch rounds to bf16 and the branches add with one
      bf16 round, exactly as the eager autograd engine does at the two
      ``x.float()`` cast nodes of ``eager_zero_rms_norm``; bitwise-equal to
      that expression.

    Both faces replicate the eager square backward's ``x.pow(1)`` as
    ``exp(log(|x|))`` with the sign re-applied (aclnn pow face, 0/4096
    diffs on signed probes; naive ``exp(log(x))`` is NaN for x < 0). The
    row dot keeps the eager chain's reduce order: at width 1536 it
    lane-accumulates the three 512-wide product chunks left-assoc, other
    widths are power-of-two where the single-tile tree matches and the
    post-reduce ``/ D`` is exact (the 1536 forward mean scales each squared
    element by fp32(1/D) before the chunked reduce). The backward ``dgamma``
    is order-grade, not bitwise: the eager face reduces it with one aclnn
    ``sum(0)`` whose reduction order is a hardware tiling function of the
    (rows, width) shape; matching it in-kernel would need a second full pass
    over the gradient (measured budget: order-of-magnitude above the step
    time gate), so dgamma keeps per-program fp32 partials reduced by a
    deterministic ``sum(0)``. Backward prunes the unused direction at compile
    time (a frozen input runs dgamma-only, a frozen weight runs dx-only; the
    unused output pointer argument is never dereferenced). Double backward is
    supported: under ``create_graph=True`` the backward switches to an
    autograd-trackable eager formulation mirroring the selected face's
    rounding (rstd recomputed in-graph so the second-order terms survive
    differentiation), which the engine can differentiate again.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float, two_round: bool = False) -> torch.Tensor:
        d = x.shape[-1]
        m = x.numel() // d
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        rstd = torch.empty(m, dtype=torch.float32, device=x.device)
        br = _ZC_NORM_BR_BY_D[d]
        nprogs = min(_ZC_NORM_MAX_PROGS, triton.cdiv(m, br))
        rs = _zc_row_stride(x, d)
        _direct_launch(
            _zc_rms_norm_fwd_kernel,
            "zc_norm_fwd",
            nprogs,
            x,
            w,
            out,
            rstd,
            m,
            rs,
            1.0 / d,
            eps,
            D=d,
            BR=br,
            num_warps=_ZC_NORM_WARPS_BY_D[d],
        )
        ctx.save_for_backward(x, w, rstd)
        ctx.rs = rs
        ctx.eps = eps
        ctx.two_round = bool(two_round)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        x, w, rstd = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None, None
        if torch.is_grad_enabled():
            # create_graph=True reaches here: an autograd-trackable eager
            # formulation mirroring the selected face's rounding (rstd
            # recomputed in-graph so the second-order terms survive
            # differentiation). The 2-round face rounds each branch to the
            # stored dtype separately, then adds; the 1-round face adds in
            # fp32 and rounds once.
            d = x.shape[-1]
            m = x.numel() // d
            xf = x.float()
            dyf = dy.float()
            rstd_e = torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
            gamma = (w + 1.0).float()
            dn = dyf * gamma
            b_dot = (dn * xf).sum(-1, keepdim=True)
            r3 = (rstd_e * rstd_e) * rstd_e
            da = (b_dot * r3) * -0.5
            dsq2 = (da / d) * 2.0
            dw = (dyf * (xf * rstd_e)).reshape(m, d).sum(0) if need_dw else None
            if need_dx:
                if ctx.two_round:
                    dxa = (dn * rstd_e).to(x.dtype)
                    dxb = (dsq2 * xf.pow(1)).to(x.dtype)
                    dx = dxa + dxb
                else:
                    dxa = dn * rstd_e
                    dxb = dsq2 * xf.pow(1)
                    dx = (dxa + dxb).to(x.dtype)
            else:
                dx = None
            return dx, dw, None, None
        d = x.shape[-1]
        m = x.numel() // d
        br = _ZC_NORM_BWD_BR_BY_D[d]
        nprogs = min(_ZC_NORM_MAX_PROGS, triton.cdiv(m, br))
        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device) if need_dx else None
        dw_part = torch.empty(nprogs, d, dtype=torch.float32, device=x.device) if need_dw else None
        dy_c = dy.contiguous()
        _direct_launch(
            _zc_rms_norm_bwd_kernel,
            "zc_norm_bwd",
            nprogs,
            x,
            w,
            rstd,
            dy_c,
            # A pruned direction's pointer is never dereferenced (the store is
            # compiled out); a live tensor only fills the argument slot.
            dx if need_dx else dy_c,
            dw_part if need_dw else x,
            m,
            ctx.rs,
            D=d,
            BR=br,
            DO_DX=need_dx,
            DO_DW=need_dw,
            ONE_ROUND=not ctx.two_round,
            num_warps=_ZC_NORM_WARPS_BY_D[d],
        )
        dw = dw_part.sum(0) if dw_part is not None else None
        return dx, dw, None, None


@triton.jit(do_not_specialize=["M", "RS"])
def _zc_rms_norm_fwd_kernel(x_ptr, w_ptr, o_ptr, rstd_ptr, M, RS, minv, eps, D: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    if D == 1536:
        # 1536 face: aclnnMean scales each squared element by fp32(1/D)
        # (passed in as minv so the constant carries torch's double-rounded
        # value) before the row reduce, and the reduce lane-accumulates the
        # three 512-wide vector chunks left-assoc before one 512-lane tree.
        c_off = tl.arange(0, 512)
        w0 = tl.load(w_ptr + c_off).to(tl.float32)
        w1 = tl.load(w_ptr + 512 + c_off).to(tl.float32)
        w2 = tl.load(w_ptr + 1024 + c_off).to(tl.float32)
        g0 = (w0 + 1.0).to(tl.bfloat16).to(tl.float32)
        g1 = (w1 + 1.0).to(tl.bfloat16).to(tl.float32)
        g2 = (w2 + 1.0).to(tl.bfloat16).to(tl.float32)
        for t in range(pid, tl.cdiv(M, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < M
            r64 = rows[:, None].to(tl.int64)
            base = r64 * RS + c_off[None, :]
            x0 = tl.load(x_ptr + base, mask=rmask[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base + 512, mask=rmask[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + 1024, mask=rmask[:, None], other=0.0).to(tl.float32)
            acc = ((x0 * x0) * minv + (x1 * x1) * minv) + (x2 * x2) * minv
            rstd = tl.rsqrt(tl.sum(acc, 1) + eps)
            tl.store(
                o_ptr + r64 * D + c_off[None, :],
                (x0 * rstd[:, None] * g0[None, :]).to(o_ptr.dtype.element_ty),
                mask=rmask[:, None],
            )
            tl.store(
                o_ptr + r64 * D + 512 + c_off[None, :],
                (x1 * rstd[:, None] * g1[None, :]).to(o_ptr.dtype.element_ty),
                mask=rmask[:, None],
            )
            tl.store(
                o_ptr + r64 * D + 1024 + c_off[None, :],
                (x2 * rstd[:, None] * g2[None, :]).to(o_ptr.dtype.element_ty),
                mask=rmask[:, None],
            )
            tl.store(rstd_ptr + rows, rstd, mask=rmask)
    else:
        c_off = tl.arange(0, D)
        w = tl.load(w_ptr + c_off).to(tl.float32)
        # gamma mirrors the eager effective_weight: the +1 lands in the weight's
        # dtype (bf16 add rounds), then upcasts to fp32 exactly.
        gamma = (w + 1.0).to(tl.bfloat16).to(tl.float32)
        for t in range(pid, tl.cdiv(M, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < M
            r64 = rows[:, None].to(tl.int64)
            x = tl.load(x_ptr + r64 * RS + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
            y = x * rstd[:, None] * gamma[None, :]
            tl.store(o_ptr + r64 * D + c_off[None, :], y.to(o_ptr.dtype.element_ty), mask=rmask[:, None])
            tl.store(rstd_ptr + rows, rstd, mask=rmask)


@triton.jit(do_not_specialize=["M", "RS"])
def _zc_rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dw_ptr,
    M,
    RS,
    D: tl.constexpr,
    BR: tl.constexpr,
    DO_DX: tl.constexpr,
    DO_DW: tl.constexpr,
    ONE_ROUND: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    if D == 1536:
        c_off = tl.arange(0, 512)
        if DO_DX:
            w0 = tl.load(w_ptr + c_off).to(tl.float32)
            w1 = tl.load(w_ptr + 512 + c_off).to(tl.float32)
            w2 = tl.load(w_ptr + 1024 + c_off).to(tl.float32)
            g0 = (w0 + 1.0).to(tl.bfloat16).to(tl.float32)
            g1 = (w1 + 1.0).to(tl.bfloat16).to(tl.float32)
            g2 = (w2 + 1.0).to(tl.bfloat16).to(tl.float32)
        acc_w0 = tl.zeros((512,), tl.float32)
        acc_w1 = tl.zeros((512,), tl.float32)
        acc_w2 = tl.zeros((512,), tl.float32)
        for t in range(pid, tl.cdiv(M, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < M
            r64 = rows[:, None].to(tl.int64)
            base = r64 * RS + c_off[None, :]
            x0 = tl.load(x_ptr + base, mask=rmask[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base + 512, mask=rmask[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + 1024, mask=rmask[:, None], other=0.0).to(tl.float32)
            dy0 = tl.load(dy_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            dy1 = tl.load(dy_ptr + r64 * D + 512 + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + r64 * D + 1024 + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
            if DO_DW:
                acc_w0 += tl.sum(dy0 * (x0 * rstd[:, None]), 0)
                acc_w1 += tl.sum(dy1 * (x1 * rstd[:, None]), 0)
                acc_w2 += tl.sum(dy2 * (x2 * rstd[:, None]), 0)
            if DO_DX:
                # Two independent grad branches: A the product-path grad, B
                # the mean/square-path grad. The square backward's
                # ``x.pow(1)`` is exp(log(|x|)) with the sign re-applied
                # (aclnn pow face, 0/4096 diffs on signed probes; naive
                # exp(log(x)) is NaN for x < 0). The pow(1) replication costs
                # roughly a fifth of the backward kernel; a plain ``x`` factor
                # is faster but no longer matches the reference face bitwise,
                # so it is not used. The row dot lane-accumulates the three
                # 512-wide product chunks left-assoc (aclnn's plain-sum
                # reduce order at 1536), while the mean backward divides for
                # real. ONE_ROUND keeps both branches in fp32 and rounds the
                # sum once (bitwise vs the F.rms_norm composite at this
                # width); otherwise each branch rounds to bf16 first and the
                # branches add with one bf16 round (bitwise vs the eager
                # two-upcast expression).
                dn0 = dy0 * g0[None, :]
                dn1 = dy1 * g1[None, :]
                dn2 = dy2 * g2[None, :]
                b_dot = tl.sum((dn0 * x0 + dn1 * x1) + dn2 * x2, 1)
                r3 = (rstd * rstd) * rstd
                da = (b_dot * r3) * -0.5
                dsq2 = (da / D) * 2.0
                e0 = tl.exp(tl.log(tl.abs(x0)))
                e1 = tl.exp(tl.log(tl.abs(x1)))
                e2 = tl.exp(tl.log(tl.abs(x2)))
                p10 = tl.where(x0 >= 0, e0, -e0)
                p11 = tl.where(x1 >= 0, e1, -e1)
                p12 = tl.where(x2 >= 0, e2, -e2)
                dxa0 = dn0 * rstd[:, None]
                dxb0 = dsq2[:, None] * p10
                dxa1 = dn1 * rstd[:, None]
                dxb1 = dsq2[:, None] * p11
                dxa2 = dn2 * rstd[:, None]
                dxb2 = dsq2[:, None] * p12
                if not ONE_ROUND:
                    dxa0 = dxa0.to(tl.bfloat16)
                    dxb0 = dxb0.to(tl.bfloat16)
                    dxa1 = dxa1.to(tl.bfloat16)
                    dxb1 = dxb1.to(tl.bfloat16)
                    dxa2 = dxa2.to(tl.bfloat16)
                    dxb2 = dxb2.to(tl.bfloat16)
                tl.store(
                    dx_ptr + r64 * D + c_off[None, :],
                    (dxa0 + dxb0).to(dx_ptr.dtype.element_ty),
                    mask=rmask[:, None],
                )
                tl.store(
                    dx_ptr + r64 * D + 512 + c_off[None, :],
                    (dxa1 + dxb1).to(dx_ptr.dtype.element_ty),
                    mask=rmask[:, None],
                )
                tl.store(
                    dx_ptr + r64 * D + 1024 + c_off[None, :],
                    (dxa2 + dxb2).to(dx_ptr.dtype.element_ty),
                    mask=rmask[:, None],
                )
        if DO_DW:
            tl.store(dw_ptr + pid * D + c_off, acc_w0)
            tl.store(dw_ptr + pid * D + 512 + c_off, acc_w1)
            tl.store(dw_ptr + pid * D + 1024 + c_off, acc_w2)
    else:
        c_off = tl.arange(0, D)
        if DO_DX:
            w = tl.load(w_ptr + c_off).to(tl.float32)
            gamma = (w + 1.0).to(tl.bfloat16).to(tl.float32)
        acc_w = tl.zeros((D,), tl.float32)
        for t in range(pid, tl.cdiv(M, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < M
            r64 = rows[:, None].to(tl.int64)
            x = tl.load(x_ptr + r64 * RS + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + r64 * D + c_off[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
            if DO_DW:
                n = x * rstd[:, None]
                acc_w += tl.sum(dy * n, 0)
            if DO_DX:
                # Two independent grad branches: A the product-path grad, B
                # the mean/square-path grad. The square backward's
                # ``x.pow(1)`` is exp(log(|x|)) with the sign re-applied
                # (aclnn pow face, 0/4096 diffs on signed probes; naive
                # exp(log(x)) is NaN for x < 0). The pow(1) replication costs
                # roughly a fifth of the backward kernel; a plain ``x`` factor
                # is faster but no longer matches the reference face bitwise,
                # so it is not used. ONE_ROUND keeps both branches in fp32
                # and rounds the sum once (bitwise vs the F.rms_norm
                # composite at this width); otherwise each branch rounds to
                # bf16 first and the branches add with one bf16 round
                # (bitwise vs the eager two-upcast expression).
                dn = dy * gamma[None, :]
                b_dot = tl.sum(dn * x, 1)
                r3 = (rstd * rstd) * rstd
                da = (b_dot * r3) * -0.5
                dsq2 = (da / D) * 2.0
                e = tl.exp(tl.log(tl.abs(x)))
                p1 = tl.where(x >= 0, e, -e)
                dxa = dn * rstd[:, None]
                dxb = dsq2[:, None] * p1
                if not ONE_ROUND:
                    dxa = dxa.to(tl.bfloat16)
                    dxb = dxb.to(tl.bfloat16)
                dx = dxa + dxb
                tl.store(dx_ptr + r64 * D + c_off[None, :], dx.to(dx_ptr.dtype.element_ty), mask=rmask[:, None])
        if DO_DW:
            tl.store(dw_ptr + pid * D + c_off, acc_w)
