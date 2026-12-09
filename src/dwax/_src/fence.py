# Copyright (c) 2026, Nathaniel Starkman.
"""A fusion boundary for double-word results.

Without one, XLA's fusion inlines (recomputes) each double-word subgraph into
every consumer, and compile time and run time blow up on composed functions.
On XLA:CPU its fusion emitter can take minutes to run one kernel once a slice
reads a large elementwise graph. With a fence after each double-word
operation, each operation is one fusion.

`lax.optimization_barrier` fences on accelerators, but XLA:CPU expands
barriers before fusion. There the fence is a conditional, which XLA cannot
fuse across. Inside Pallas kernels (Triton, Mosaic) it is an identity: there
is no XLA fusion there (see `kernels.barrier`).
"""

__all__ = ("fence", "fence_p")

from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .eft import fast_two_sum

fence_p = Primitive("dwax_fence")
fence_p.multiple_results = True


def _renormalize(hi: Any, lo: Any) -> tuple[Any, Any]:
    # Exact on a normalised pair; where ``lo`` is zero (signed zeros, inf,
    # NaN) the pair is returned as is.
    s, e = fast_two_sum(hi, lo)
    zero = lo == 0
    return jnp.where(zero, hi, s), jnp.where(zero, lo, e)


def _keep(hi: Any, lo: Any) -> tuple[Any, Any]:
    return hi, lo


def _cpu(hi: Any, lo: Any) -> list[Any]:
    # The branch is data-dependent (``hi[0]`` is NaN), so XLA cannot simplify
    # the conditional away. Both branches return the pair unchanged.
    if hi.size == 0:
        return [hi, lo]
    h0 = hi.ravel()[0]
    return list(lax.cond(jnp.isnan(h0), _renormalize, _keep, hi, lo))


def _barrier(hi: Any, lo: Any) -> list[Any]:
    return list(lax.optimization_barrier((hi, lo)))


fence_p.def_impl(lambda hi, lo: [hi, lo])
fence_p.def_abstract_eval(lambda hi, lo: [hi, lo])
mlir.register_lowering(fence_p, mlir.lower_fun(_barrier, multiple_results=True))
mlir.register_lowering(
    fence_p, mlir.lower_fun(_cpu, multiple_results=True), platform="cpu"
)


def _jvp(primals: Any, tangents: Any) -> Any:
    return fence_p.bind(*primals), [ad.instantiate_zeros(t) for t in tangents]


ad.primitive_jvps[fence_p] = _jvp
batching.primitive_batchers[fence_p] = lambda args, dims: (fence_p.bind(*args), dims)


def fence(x: Any) -> Any:
    """Return the pair `x` unchanged, behind a fusion boundary."""
    hi, lo = fence_p.bind(x.hi, x.lo)
    return type(x)(hi, lo)
