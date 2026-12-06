# Copyright (c) 2026, Nathaniel Starkman.
"""Double-word algorithms on `DoubleWord` values.

Addition and multiplication are the "accurate" algorithms of Joldes, Muller
and Popescu, "Tight and rigorous error bounds for basic building blocks of
double-word arithmetic", ACM TOMS 44(2), 2017. With unit roundoff ``u`` of the
component dtype (``2**-24`` for float32) their relative errors are bounded by
about ``3u**2`` (add) and ``5u**2`` (multiply, no-FMA variant).
"""

__all__ = (
    "add",
    "div",
    "dot_general",
    "integer_pow",
    "mul",
    "neg",
    "pairwise_sum",
    "sqrt",
    "sub",
)

from collections.abc import Sequence

import jax.numpy as jnp

from .core import DoubleWord
from .eft import fast_two_sum, two_prod, two_sum


def _renorm(s: jnp.ndarray, e: jnp.ndarray) -> DoubleWord:
    return DoubleWord(*fast_two_sum(s, e))


def neg(x: DoubleWord) -> DoubleWord:
    """``-x`` (exact)."""
    return DoubleWord(-x.hi, -x.lo)


def add(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    """``x + y``: AccurateDWPlusDW, relative error <= 3u^2."""
    s, e = two_sum(x.hi, y.hi)
    t, f = two_sum(x.lo, y.lo)
    e = e + t
    s, e = fast_two_sum(s, e)
    e = e + f
    return _renorm(s, e)


def sub(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    """``x - y``."""
    return add(x, neg(y))


def mul(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    """``x * y``: DWTimesDW without FMA, relative error <= ~5u^2."""
    p, e = two_prod(x.hi, y.hi)
    e = e + (x.hi * y.lo + x.lo * y.hi)
    return _renorm(p, e)


def div(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    """``x / y``: long division with two correction steps."""
    q1 = x.hi / y.hi
    r = sub(x, mul(DoubleWord(q1), y))
    q2 = r.hi / y.hi
    r = sub(r, mul(DoubleWord(q2), y))
    q3 = r.hi / y.hi
    s, e = fast_two_sum(q1, q2)
    return add(DoubleWord(s, e), DoubleWord(q3))


def sqrt(x: DoubleWord) -> DoubleWord:
    """``sqrt(x)``: one Newton step from the component-precision root."""
    q = jnp.sqrt(x.hi)
    r = sub(x, DoubleWord(*two_prod(q, q)))
    corr = jnp.where(q == 0, jnp.zeros_like(q), r.hi / (q + q))
    return _renorm(q, corr)


def integer_pow(x: DoubleWord, n: int) -> DoubleWord:
    """``x ** n`` for a Python integer `n`, by repeated squaring."""
    if n < 0:
        return div(DoubleWord(jnp.ones_like(x.hi)), integer_pow(x, -n))
    out = DoubleWord(jnp.ones_like(x.hi))
    base = x
    while n:
        if n & 1:
            out = mul(out, base)
        n >>= 1
        if n:
            base = mul(base, base)
    return out


def pairwise_sum(x: DoubleWord, axis: int) -> DoubleWord:
    """Sum along `axis` by a balanced tree of double-word adds.

    ``ceil(log2(n))`` vectorised steps; error grows like ``log2(n) * u**2``.
    """
    hi = jnp.moveaxis(x.hi, axis, 0)
    lo = jnp.moveaxis(x.lo, axis, 0)
    if hi.shape[0] == 0:
        return DoubleWord(jnp.zeros(hi.shape[1:], hi.dtype))
    while hi.shape[0] > 1:
        if hi.shape[0] % 2:
            pad = [(0, 1)] + [(0, 0)] * (hi.ndim - 1)
            hi, lo = jnp.pad(hi, pad), jnp.pad(lo, pad)
        c = add(DoubleWord(hi[0::2], lo[0::2]), DoubleWord(hi[1::2], lo[1::2]))
        hi, lo = c.hi, c.lo
    return DoubleWord(hi[0], lo[0])


def _arrange(  # noqa: PLR0913
    a: jnp.ndarray,
    batch: Sequence[int],
    free: Sequence[int],
    contract: Sequence[int],
    n_other_free: int,
    *,
    left: bool,
) -> jnp.ndarray:
    """Transpose to (batch, free, contract) and add size-1 axes to broadcast."""
    a = jnp.transpose(a, [*batch, *free, *contract])
    nb, nf = len(batch), len(free)
    shape = list(a.shape)
    ones = [1] * n_other_free
    mid = shape[nb : nb + nf] + ones if left else ones + shape[nb : nb + nf]
    return a.reshape(shape[:nb] + mid + shape[nb + nf :])


def dot_general(
    lhs: DoubleWord,
    rhs: DoubleWord,
    dimension_numbers: tuple[
        tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]
    ],
) -> DoubleWord:
    """`jax.lax.dot_general` with exact products and a compensated sum.

    Output layout matches `jax.lax.dot_general`: batch, lhs free, rhs free.
    This materialises the full broadcast product, O(batch * M * N * K)
    memory; a blocked kernel is future work.
    """
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(lhs.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(rhs.ndim) if d not in rc and d not in rb]

    def arrange_l(a: jnp.ndarray) -> jnp.ndarray:
        return _arrange(a, lb, lfree, lc, len(rfree), left=True)

    def arrange_r(a: jnp.ndarray) -> jnp.ndarray:
        return _arrange(a, rb, rfree, rc, len(lfree), left=False)

    prod = mul(
        DoubleWord(arrange_l(lhs.hi), arrange_l(lhs.lo)),
        DoubleWord(arrange_r(rhs.hi), arrange_r(rhs.lo)),
    )
    flat = (*prod.hi.shape[: prod.ndim - len(lc)], -1)
    prod = DoubleWord(prod.hi.reshape(flat), prod.lo.reshape(flat))
    return pairwise_sum(prod, prod.ndim - 1)
