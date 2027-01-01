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
produce. Exact zeros keep the sign IEEE gives them. ``checks="none"`` (see
`precision`) drops that fix-up.

The ``*_fp`` functions take one plain operand ``y`` of the component dtype
(a double-word number with ``lo = 0``) and use the cheaper mixed algorithms of
the same paper: DWPlusFP (Algorithm 4, ``2u**2``), DWTimesFP2/DWTimesFP3
(Algorithms 8 and 9, ``3u**2`` / ``2u**2``) and DWDivFP3 (Algorithm 15,
``3u**2``).
"""

__all__ = (
    "P",
    "Pair",
    "add",
    "add_fp",
    "div",
    "div_fp",
    "dot_general",
    "integer_pow",
    "mul",
    "mul_fp",
    "neg",
    "pairwise_sum",
    "precision",
    "sqrt",
    "sub",
)

import contextlib
import math
from collections.abc import Iterator, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax._src import config as jax_config

from .eft import (
    _ALGORITHM,
    _CHECKS,
    TwoProdAlgorithm,
    _check,
    fast_two_sum,
    two_prod,
    two_sum,
)

# The `accuracy` setting of `precision` (see `eft._ALGORITHM` for why a JAX
# config state).
_ACCURACY = jax_config.enum_state(
    "dwax_accuracy",
    ["accurate", "sloppy"],
    "accurate",
    "dwax add and div algorithms: 'accurate' or 'sloppy' (SloppyDWPlusDW, "
    "DWDivDW2, DWDivFP3).",
    include_in_jit_key=True,
    include_in_trace_context=True,
)


@contextlib.contextmanager
def precision(
    *,
    checks: Literal["ieee", "none"] | None = None,
    accuracy: Literal["accurate", "sloppy"] | None = None,
    two_prod: TwoProdAlgorithm | None = None,  # pylint: disable=redefined-outer-name
) -> Iterator[None]:
    """Set dwax's trace-time settings inside a ``with`` block (this thread only).

    Settings left as None keep their current value; all are restored on exit.
    They are read when a function is traced and are part of JAX's jit cache
    keys, so a jitted function re-traces when they change.

    The block covers the `dwax.pair` and `DoubleWord` operations traced or run
    inside it, also where it is itself inside a jitted function: two operations
    of one function can have different settings. A `DoubleWord` operation keeps
    its settings in its derivatives and under `jax.vmap`, wherever those are
    taken. Cotangents of a value used more than once are added under the settings
    in force where the gradient is taken.

    JAX transforms used inside `quax.quaxify` are the exception. They see plain
    `jax.lax` operations, which keep no settings:

    - a block in a function given to `jax.jit`, `jax.checkpoint` or control flow
      (`jax.lax.scan`, `jax.lax.cond`, ...) there has no effect: put the block
      around that call;
    - the backward pass of `jax.grad` there has the settings in force where the
      gradient is taken, not those of a block in the function.

    - `checks`: ``"ieee"`` (default) returns ``(fl(x op y), 0)`` wherever the
      plain result is inf or NaN, and IEEE's signed zeros. ``"none"`` skips
      those fix-ups (an ``isfinite`` and a few selects per operation), and
      `two_prod_split`'s rescaling of tiny and huge products. Only for
      finite inputs and results whose products stay in
      ``[2**(2p) * smallest_normal, max / 8]`` (about ``[3e-24, 4e37]`` in
      float32): there it is bit-identical to ``"ieee"`` except for the sign
      of exact zeros. Below that range it is less accurate than a plain
      product; overflow gives NaN, not inf.
    - `accuracy`: ``"accurate"`` (default) or ``"sloppy"``. Sloppy addition is
      SloppyDWPlusDW (Joldes, Muller and Popescu 2017, Algorithm 5): 11 flops
      instead of 20, but no relative error bound when ``x`` and ``y`` cancel
      (absolute error about ``3u**2 (|x| + |y|)``). Sloppy division is DWDivDW2
      (Algorithm 17, one correction step, ``15u**2 + 56u**3``) and, by a plain
      float, DWDivFP3 (Algorithm 15, ``3u**2``). Multiplication is the same
      in both: DWTimesDW1 already drops the ``lo * lo`` term.
    - `two_prod`: as `dwax.eft.two_prod_algorithm`.

    Examples
    --------
    >>> import dwax
    >>> from dwax import pair
    >>> with dwax.precision(checks="none", accuracy="sloppy"):
    ...     x = pair.add(pair.from_float(0.1), pair.from_float(0.2))
    >>> round(float(pair.to_numpy(x)), 14)
    0.3

    """
    if checks not in (None, "ieee", "none"):
        msg = f"unknown checks {checks!r}"
        raise ValueError(msg)
    if accuracy not in (None, "accurate", "sloppy"):
        msg = f"unknown accuracy {accuracy!r}"
        raise ValueError(msg)
    if two_prod is not None:
        _check(two_prod)
    with contextlib.ExitStack() as stack:
        for state, value in (
            (_CHECKS, checks),
            (_ACCURACY, accuracy),
            (_ALGORITHM, two_prod),
        ):
            if value is not None:
                stack.enter_context(state(value))
        yield


def _sloppy() -> bool:
    return _ACCURACY.value == "sloppy"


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
    (a division by infinity). A no-op under ``checks="none"``.
    """
    if _CHECKS.value == "none":
        return out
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
    """``x + y``: AccurateDWPlusDW, relative error <= 3u^2.

    Under ``accuracy="sloppy"``, SloppyDWPlusDW (Algorithm 5): no relative bound
    under cancellation, absolute error about ``3u^2 (|x| + |y|)``.
    """
    s, e = two_sum(x.hi, y.hi)
    if _sloppy():
        return _fixup(_renorm(s, e + (x.lo + y.lo)), x.hi + y.hi)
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
    """``x / y``: long division with two correction steps.

    Under ``accuracy="sloppy"``, DWDivDW2 (Algorithm 17): one correction step
    with DWTimesFP1 (Algorithm 7), relative error <= 15u^2 + 56u^3.
    """
    if _sloppy():
        th = x.hi / y.hi
        ch, cl1 = two_prod(y.hi, th)  # DWTimesFP1(y, th)
        t, tl1 = fast_two_sum(ch, y.lo * th)
        rh, rl = fast_two_sum(t, tl1 + cl1)
        tl = ((x.hi - rh) + (x.lo - rl)) / y.hi
        return _fixup(_renorm(th, tl), th, quotient=True)
    q1 = x.hi / y.hi
    r = sub(x, mul(P(q1), y))
    q2 = r.hi / y.hi
    r = sub(r, mul(P(q2), y))
    q3 = r.hi / y.hi
    s, e = fast_two_sum(q1, q2)
    return _fixup(add(P(s, e), P(q3)), q1, quotient=True)


def add_fp(x: Pair, y: jnp.ndarray) -> Pair:
    """``x + y`` for a plain `y` of the component dtype: DWPlusFP (Algorithm 4).

    Relative error <= 2u^2. With ``y`` as ``(y, 0)`` it gives the same value as
    `add` (AccurateDWPlusDW then only adds zeros), in 10 flops instead of 20.
    """
    s, e = two_sum(x.hi, y)
    return _fixup(_renorm(s, x.lo + e), x.hi + y)


def mul_fp(x: Pair, y: jnp.ndarray) -> Pair:
    """``x * y`` for a plain `y` of the component dtype.

    DWTimesFP2 (Algorithm 8, relative error <= 3u^2), which is DWTimesFP3
    (Algorithm 9, <= 2u^2) where the compiler contracts ``cl1 + xl * y`` into
    one FMA. The same value as `mul` with ``y`` as ``(y, 0)``, without its
    ``xh * 0`` term.
    """
    p, e = two_prod(x.hi, y)
    return _fixup(_renorm(p, e + x.lo * y), x.hi * y)


def div_fp(x: Pair, y: jnp.ndarray) -> Pair:
    """``x / y`` for a plain `y` of the component dtype.

    Under ``accuracy="sloppy"``, DWDivFP3 (Algorithm 15): relative error
    <= 3u^2, one division correction. Otherwise `div` with ``y`` as ``(y, 0)``
    (the same values as before).
    """
    if _sloppy():
        th = x.hi / y
        ph, pl = two_prod(th, y)
        tl = (((x.hi - ph) - pl) + x.lo) / y  # x.hi - ph exact (Sterbenz)
        return _fixup(_renorm(th, tl), th, quotient=True)
    return div(x, P(y))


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
    "lt_to": jax.lax.lt_to_p.bind,
    "le_to": jax.lax.le_to_p.bind,
    "eq_to": jax.lax.eq_to_p.bind,
}


def compare(op: str, x: Pair, y: Pair) -> jax.Array:
    """Compare normalised pairs: ``hi`` decides unless the ``hi`` are equal.

    The ``_to`` ones are the total orders: ``-0 < 0``, and a NaN has a place at
    an end. That is about ``hi``. The sign of a zero ``lo`` means nothing.
    """
    lo_op = op.removesuffix("_to")
    same = x.hi == y.hi if op == lo_op else _CMP["eq_to"](x.hi, y.hi)
    return jnp.where(same, _CMP[lo_op](x.lo, y.lo), _CMP[op](x.hi, y.hi))
