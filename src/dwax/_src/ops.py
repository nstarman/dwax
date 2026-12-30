# Copyright (c) 2026, Nathaniel Starkman.
"""Double-word algorithms on ``(hi, lo)`` pairs of plain arrays.

These are the implementations (the ``expand`` rules) behind the hijax
primitives in `dwax._src.prims`; nothing here knows about hijax or quax.

Addition and multiplication are the "accurate" algorithms of Joldes, Muller
and Popescu, "Tight and rigorous error bounds for basic building blocks of
double-word arithmetic", ACM TOMS 44(2), 2017. With unit roundoff ``u`` of the
component dtype (``2**-24`` for float32) their relative errors are bounded by
about ``3u**2`` (add) and ``7u**2`` (multiply, no-FMA variant DWTimesDW1).

Special values follow IEEE semantics on ``hi``: whenever the plain
component-precision result is not finite (inf, overflow, NaN), it is returned
as ``(result, 0)`` instead of the NaN the error-free transformations would
produce. Exact zeros keep the sign IEEE gives them.
"""

__all__ = (
    "P",
    "Pair",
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

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .eft import fast_two_sum, two_prod, two_sum


class Pair(NamedTuple):
    """A double-word value: two plain arrays of one float dtype and shape.

    The value is ``hi + lo``, kept normalised (``hi == fl(hi + lo)``). A
    named tuple, so a JAX pytree: it passes through `jax.jit`, `jax.vmap` and
    loop carries as is.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.pair import Pair
    >>> p = Pair(jnp.float32(1.0), jnp.float32(2.0**-30))
    >>> p.hi, p.lo
    (Array(1., dtype=float32), Array(9.313226e-10, dtype=float32))

    """

    hi: jax.Array
    lo: jax.Array

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.hi.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape."""
        return self.hi.shape


def P(hi: jax.Array, lo: jax.Array | None = None) -> Pair:  # noqa: N802
    """Build a `Pair`, with ``lo = 0`` if omitted."""
    return Pair(hi, jnp.zeros_like(hi) if lo is None else lo)


def _renorm(s: jnp.ndarray, e: jnp.ndarray) -> Pair:
    return P(*fast_two_sum(s, e))


def _fixup(out: Pair, naive: jnp.ndarray, *, quotient: bool = False) -> Pair:
    """Fall back to the plain result where it is not finite, or is a zero.

    `naive` is the operation done once in component precision. Where it is
    inf or NaN the double-word algorithm would give NaN, so use it as is. Where
    the double-word result is exactly zero, use `naive`'s signed zero. A
    `quotient` is zero wherever `naive` is, and there its error terms can be NaN
    (a division by infinity).
    """
    finite = jnp.isfinite(naive)
    zero = naive == 0 if quotient else (out.hi == 0) & (naive == 0)
    keep = finite & (zero ^ True)
    return P(
        jnp.where(keep, out.hi, naive), jnp.where(keep, out.lo, jnp.zeros_like(naive))
    )


def neg(x: Pair) -> Pair:
    """``-x`` (exact)."""
    return P(-x.hi, -x.lo)


def add(x: Pair, y: Pair) -> Pair:
    """``x + y``: AccurateDWPlusDW, relative error <= 3u^2."""
    s, e = two_sum(x.hi, y.hi)
    t, f = two_sum(x.lo, y.lo)
    e = e + t
    s, e = fast_two_sum(s, e)
    e = e + f
    return _fixup(_renorm(s, e), x.hi + y.hi)


def sub(x: Pair, y: Pair) -> Pair:
    """``x - y``."""
    return add(x, neg(y))


def mul(x: Pair, y: Pair) -> Pair:
    """``x * y``: DWTimesDW1 (no FMA), relative error <= 7u^2.

    With the default FMA-proof `two_prod`, whose error term is rounded at most
    twice, the bound grows by about ``4u^2``.
    """
    p, e = two_prod(x.hi, y.hi)
    e = e + (x.hi * y.lo + x.lo * y.hi)
    return _fixup(_renorm(p, e), x.hi * y.hi)


def div(x: Pair, y: Pair) -> Pair:
    """``x / y``: long division with two correction steps."""
    q1 = x.hi / y.hi
    r = sub(x, mul(P(q1), y))
    q2 = r.hi / y.hi
    r = sub(r, mul(P(q2), y))
    q3 = r.hi / y.hi
    s, e = fast_two_sum(q1, q2)
    return _fixup(add(P(s, e), P(q3)), q1, quotient=True)


def sqrt(x: Pair) -> Pair:
    """``sqrt(x)``: one Newton step from the component-precision root."""
    q = jnp.sqrt(x.hi)
    r = sub(x, P(*two_prod(q, q)))
    corr = jnp.where(q == 0, jnp.zeros_like(q), r.hi / (q + q))
    return _fixup(_renorm(q, corr), q)


def integer_pow(x: Pair, n: int) -> Pair:
    """``x ** n`` for a Python integer `n`, by repeated squaring."""
    if n < 0:
        return div(P(jnp.ones_like(x.hi)), integer_pow(x, -n))
    out = P(jnp.ones_like(x.hi))
    base = x
    while n:
        if n & 1:
            out = mul(out, base)
        n = n >> 1  # `>>=` would halve a caller's NumPy exponent in place
        if n:
            base = mul(base, base)
    return out


def pairwise_sum(x: Pair, axis: int) -> Pair:
    """Sum along `axis` by a balanced tree of double-word adds.

    ``ceil(log2(n))`` vectorised steps; error grows like ``log2(n) * u**2``.
    """
    hi = jnp.moveaxis(x.hi, axis, 0)
    lo = jnp.moveaxis(x.lo, axis, 0)
    if hi.shape[0] == 0:
        return P(jnp.zeros(hi.shape[1:], hi.dtype))
    while hi.shape[0] > 1:
        if hi.shape[0] % 2:
            pad = [(0, 1)] + [(0, 0)] * (hi.ndim - 1)
            hi, lo = jnp.pad(hi, pad), jnp.pad(lo, pad)
        c = add(P(hi[0::2], lo[0::2]), P(hi[1::2], lo[1::2]))
        hi, lo = c.hi, c.lo
    return P(hi[0], lo[0])


def _block_size(n_out: int, k: int, budget: int = 1 << 22) -> int:
    """Largest power of two <= k keeping the (n_out, kb) product under budget."""
    kb = 1
    while kb * 2 <= k and n_out * kb * 2 <= budget:
        kb *= 2
    return kb


def dot_general(
    lhs: Pair,
    rhs: Pair,
    dimension_numbers: tuple[
        tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]
    ],
) -> Pair:
    """`jax.lax.dot_general` with exact products and compensated sums.

    Output layout matches `jax.lax.dot_general`: batch, lhs free, rhs free.
    The contraction is processed in blocks of ``kb`` (a power of two chosen so
    the ``(..., kb)`` block of exact products stays small): a pairwise sum
    inside each block, and a double-word running sum across blocks. Memory is
    O(batch * M * N * kb), and the error bound grows like
    ``(log2(kb) + K / kb) * u**2``.
    """
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(lhs.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(rhs.ndim) if d not in rc and d not in rb]
    batch = [lhs.shape[d] for d in lb]
    m = [lhs.shape[d] for d in lfree]
    n = [rhs.shape[d] for d in rfree]
    k = math.prod(lhs.shape[d] for d in lc)
    out_shape = (*batch, *m, *n)
    dtype = lhs.hi.dtype

    def canon_l(a: jnp.ndarray) -> jnp.ndarray:  # (batch, m, 1.., k)
        a = jnp.transpose(a, [*lb, *lfree, *lc])
        return a.reshape(*batch, *m, *([1] * len(n)), k)

    def canon_r(a: jnp.ndarray) -> jnp.ndarray:  # (batch, 1.., n, k)
        a = jnp.transpose(a, [*rb, *rfree, *rc])
        return a.reshape(*batch, *([1] * len(m)), *n, k)

    lh, ll = canon_l(lhs.hi), canon_l(lhs.lo)
    rh, rl = canon_r(rhs.hi), canon_r(rhs.lo)
    if k == 0 or math.prod(out_shape) == 0:
        return P(jnp.zeros(out_shape, dtype))

    kb = _block_size(math.prod(out_shape), k)
    nblocks = -(-k // kb)
    pad = nblocks * kb - k
    if pad:  # zeros are exact
        widths = [(0, 0)] * (lh.ndim - 1) + [(0, pad)]
        lh, ll = jnp.pad(lh, widths), jnp.pad(ll, widths)
        widths = [(0, 0)] * (rh.ndim - 1) + [(0, pad)]
        rh, rl = jnp.pad(rh, widths), jnp.pad(rl, widths)

    def block(i: jnp.ndarray, acc: Pair) -> Pair:
        def take(a: jnp.ndarray) -> jnp.ndarray:
            return jax.lax.dynamic_slice_in_dim(a, i * kb, kb, axis=-1)

        prod = mul(P(take(lh), take(ll)), P(take(rh), take(rl)))
        return add(acc, pairwise_sum(prod, prod.ndim - 1))

    zero = P(jnp.zeros(out_shape, dtype))
    if nblocks == 1:
        return block(jnp.asarray(0), zero)
    return jax.lax.fori_loop(0, nblocks, block, zero)


def abs(x: Pair) -> Pair:
    """``|x|`` (exact)."""
    flip = x.hi < 0
    return Pair(jnp.where(flip, -x.hi, x.hi), jnp.where(flip, -x.lo, x.lo))


def sign(x: Pair) -> Pair:
    """``sign(x)``, as a double-word value with ``lo = 0``."""
    return P(jnp.sign(x.hi))


def _select_nan(x: Pair, y: Pair, take_x: jax.Array) -> Pair:
    # NaN in either operand propagates, as for `jnp.maximum`/`jnp.minimum`.
    nan = jnp.isnan(x.hi) | jnp.isnan(y.hi)
    nan_val = jnp.asarray(jnp.nan, x.hi.dtype)
    hi = jnp.where(nan, nan_val, jnp.where(take_x, x.hi, y.hi))
    lo = jnp.where(nan, jnp.zeros_like(x.lo), jnp.where(take_x, x.lo, y.lo))
    return Pair(hi, lo)


def maximum(x: Pair, y: Pair) -> Pair:
    """Elementwise maximum (NaN-propagating)."""
    return _select_nan(x, y, compare("ge", x, y))


def minimum(x: Pair, y: Pair) -> Pair:
    """Elementwise minimum (NaN-propagating)."""
    return _select_nan(x, y, compare("le", x, y))


_CMP = {
    "lt": jax.lax.lt,
    "le": jax.lax.le,
    "gt": jax.lax.gt,
    "ge": jax.lax.ge,
    "eq": jax.lax.eq,
    "ne": jax.lax.ne,
}


def compare(op: str, x: Pair, y: Pair) -> jax.Array:
    """Compare normalised pairs: ``hi`` decides unless the ``hi`` are equal."""
    fn = _CMP[op]
    return jnp.where(x.hi == y.hi, fn(x.lo, y.lo), fn(x.hi, y.hi))
