# modified from
# https://github.com/fla-org/flash-linear-attention/tree/v0.5.2/fla/modules/l2norm.py
# to support torch.compile
"""Compile-friendly ``l2norm``.

FLA decorates ``l2norm_fwd`` / ``l2norm_bwd`` with ``@dispatch('modules')``, whose wrapper is
``torch.compiler.disable``-ed. XTuner calls them from the ``forward`` / ``backward`` of
``ChunkGatedDeltaRuleFunction`` and ``ChunkKDAFunction``, which dynamo traces, so with
``torch.compile`` every linear-attention layer broke its graph there.

As in ``rms_norm_gated.py``, call FLA's functions behind custom ops. The kernels stay FLA's;
nothing is copied.
"""

import torch

from xtuner.v1.ops_core.base import OptionalDep


_FLA_L2NORM_DEP = OptionalDep("fla.modules.l2norm", install_hint="pip install flash-linear-attention")


@torch.library.custom_op(
    "xtuner::l2norm_fwd",
    mutates_args=(),
    schema="(Tensor x, float eps=1e-06, ScalarType? output_dtype=None) -> (Tensor y, Tensor rstd)",
)
def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    # custom_op 本体对 Dynamo 不透明，内部经 OptionalDep 运行时取核保证模块导入期零 fla 依赖且 fullgraph 不断图
    return _FLA_L2NORM_DEP.require().l2norm_fwd(x, eps=eps, output_dtype=output_dtype)


@l2norm_fwd.register_fake
def l2norm_fwd_fake(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    # FLA always returns contiguous tensors, whatever strides ``x`` has.
    y = torch.empty(x.shape, dtype=x.dtype if output_dtype is None else output_dtype, device=x.device)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    return y, rstd


@torch.library.custom_op(
    "xtuner::l2norm_bwd",
    mutates_args=(),
    schema="(Tensor y, Tensor rstd, Tensor dy, float eps=1e-06) -> Tensor dx",
)
def l2norm_bwd(y: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _FLA_L2NORM_DEP.require().l2norm_bwd(y, rstd, dy, eps=eps)


@l2norm_bwd.register_fake
def l2norm_bwd_fake(y: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.empty(y.shape, dtype=y.dtype, device=y.device)
