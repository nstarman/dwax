# Copyright (c) 2026, Nathaniel Starkman.
"""A fusion boundary for double-word results.

Without one, XLA's fusion inlines (recomputes) each double-word subgraph into
every consumer, and compile time and run time blow up on composed functions.
On XLA:CPU its fusion emitter can take minutes to run one kernel once a slice
reads a large elementwise graph. With a fence after each double-word
operation, each operation is one fusion.

`lax.optimization_barrier` fences on accelerators, but XLA:CPU expands
barriers before fusion. There the fence is a while loop whose condition is
false (unless ``hi[0]`` is NaN), which XLA cannot fuse across. A loop rather
than a conditional: a conditional's branch that returns its operand makes XLA
copy both words on every operation, while a loop's carry stays in place.
Inside Pallas kernels (Triton, Mosaic) it is an identity: there is no XLA
fusion there (see `kernels.barrier`).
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
    # A different-looking identity, so XLA keeps the conditional. FastTwoSum
    # is used only where it provably returns the pair unchanged: both parts
    # normal, and ``fl(hi + lo) == hi`` (then ``e == lo``).
    s, e = fast_two_sum(hi, lo)
    tiny = jnp.asarray(jnp.finfo(hi.dtype).smallest_normal, hi.dtype)
    # Normal parts only: XLA:CPU flushes subnormal inputs to zero.
    same = (
        jnp.isfinite(hi)
        & jnp.isfinite(lo)
        & (jnp.abs(lo) >= tiny)
        & (jnp.abs(hi) >= tiny)
        & (s == hi)
    )
    return jnp.where(same, s, hi), jnp.where(same, e, lo)


def _cpu(hi: Any, lo: Any) -> list[Any]:
    # The condition is data-dependent (``hi[0]`` is NaN), so XLA cannot remove
    # the loop. It runs at most once, and its body returns the pair unchanged.
    if hi.size == 0:
        return [hi, lo]

    def cond(c: tuple[Any, Any, Any]) -> Any:
        return jnp.isnan(c[0].ravel()[0]) & (c[2] == 0)

    def body(c: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
        return (*_renormalize(c[0], c[1]), c[2] + 1)

    hi, lo, _ = lax.while_loop(cond, body, (hi, lo, jnp.zeros((), jnp.int32)))
    return [hi, lo]


def _barrier(hi: Any, lo: Any) -> list[Any]:
    return list(lax.optimization_barrier((hi, lo)))


fence_p.def_impl(lambda hi, lo: [hi, lo])
fence_p.def_abstract_eval(lambda hi, lo: [hi, lo])
mlir.register_lowering(fence_p, mlir.lower_fun(_barrier, multiple_results=True))
mlir.register_lowering(
    fence_p, mlir.lower_fun(_cpu, multiple_results=True), platform="cpu"
)


def _jvp(primals: Any, tangents: Any) -> Any:
    # The fence is linear (an identity): tangents are fenced too, so the
    # backward pass gets the same one-fusion-per-operation structure.
    return fence_p.bind(*primals), fence_p.bind(
        *(ad.instantiate_zeros(t) for t in tangents)
    )


def _transpose(cts: Any, *args: Any) -> Any:
    del args
    return fence_p.bind(*(ad.instantiate_zeros(c) for c in cts))


def _batch(args: Any, dims: Any) -> Any:
    if dims[0] == dims[1]:
        return fence_p.bind(*args), dims
    size = next(a.shape[d] for a, d in zip(args, dims, strict=True) if d is not None)
    args = [batching.bdim_at_front(a, d, size) for a, d in zip(args, dims, strict=True)]
    return fence_p.bind(*args), (0, 0)


ad.primitive_jvps[fence_p] = _jvp
ad.primitive_transposes[fence_p] = _transpose
batching.primitive_batchers[fence_p] = _batch


def fence(x: Any) -> Any:
    """Return the pair `x` unchanged, behind a fusion boundary."""
    hi, lo = fence_p.bind(x.hi, x.lo)
    return type(x)(hi, lo)
