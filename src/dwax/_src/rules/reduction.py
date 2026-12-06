# Copyright (c) 2026, Nathaniel Starkman.
"""Reductions and contractions.

Both route through the kernel primitives in `dwax._src.kernels` when the
kernel mode selects Pallas, and through the `jax.numpy` algorithms otherwise.
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import quax
from jax import lax
from jaxtyping import ArrayLike

from dwax._src import ops
from dwax._src.core import DoubleWord, lift
from dwax._src.kernels import dw_matmul, dw_sum
from dwax._src.kernels.config import resolve_impl


@quax.register(lax.reduce_sum_p)
def _(x: DoubleWord, /, *, axes: tuple[int, ...], **params: Any) -> DoubleWord:
    if resolve_impl() == "reference" or not axes:
        for ax in sorted(axes, reverse=True):
            x = ops.pairwise_sum(x, ax)
        return x
    # Move the reduced axes last and flatten to (rows, n).
    keep = [d for d in range(x.ndim) if d not in axes]
    perm = [*keep, *axes]
    out_shape = tuple(x.shape[d] for d in keep)
    n = math.prod(x.shape[d] for d in axes)

    def flat(a: jax.Array) -> jax.Array:
        return jnp.transpose(a, perm).reshape(math.prod(out_shape), n)

    out = dw_sum(DoubleWord(flat(x.hi), flat(x.lo)))
    return DoubleWord(out.hi.reshape(out_shape), out.lo.reshape(out_shape))


def _dot(lhs: DoubleWord, rhs: DoubleWord, dimension_numbers: Any) -> DoubleWord:
    if resolve_impl() == "reference":
        return ops.dot_general(lhs, rhs, dimension_numbers)
    # Canonicalise to a batch of 2-D matmuls: (B, M, K) @ (B, K, N).
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(lhs.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(rhs.ndim) if d not in rc and d not in rb]
    batch = tuple(lhs.shape[d] for d in lb)
    b = math.prod(batch)
    m = math.prod(lhs.shape[d] for d in lfree)
    n = math.prod(rhs.shape[d] for d in rfree)
    k = math.prod(lhs.shape[d] for d in lc)

    def lflat(a: jax.Array) -> jax.Array:
        return jnp.transpose(a, [*lb, *lfree, *lc]).reshape(b, m, k)

    def rflat(a: jax.Array) -> jax.Array:
        return jnp.transpose(a, [*rb, *rc, *rfree]).reshape(b, k, n)

    out = jax.vmap(dw_matmul)(
        DoubleWord(lflat(lhs.hi), lflat(lhs.lo)),
        DoubleWord(rflat(rhs.hi), rflat(rhs.lo)),
    )
    shape = (
        *batch,
        *(lhs.shape[d] for d in lfree),
        *(rhs.shape[d] for d in rfree),
    )
    return DoubleWord(out.hi.reshape(shape), out.lo.reshape(shape))


@quax.register(lax.dot_general_p)
def _(
    lhs: DoubleWord, rhs: DoubleWord, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lhs, lift(rhs, lhs.hi.dtype), dimension_numbers)


@quax.register(lax.dot_general_p)
def _(
    lhs: DoubleWord, rhs: ArrayLike, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lhs, lift(rhs, lhs.hi.dtype), dimension_numbers)


@quax.register(lax.dot_general_p)
def _(
    lhs: ArrayLike, rhs: DoubleWord, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lift(lhs, rhs.hi.dtype), rhs, dimension_numbers)
