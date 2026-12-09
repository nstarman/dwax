# Copyright (c) 2026, Nathaniel Starkman.
"""Double-word elementary functions on ``(hi, lo)`` pairs.

The schemes follow the QD library's double-double functions (Hida, Li and
Bailey, 2001) and a standalone float-float implementation used on GPUs, made
generic over the component dtype:

- ``exp`` and ``expm1``: Cody-Waite reduction by ``k ln 2`` (``ln 2`` as three
  component words), a further scaling by ``2**-m``, a Taylor series of
  ``expm1``, then ``m`` squarings ``(1 + s)**2 - 1 = s (s + 2)``.
- ``log`` and ``log1p``: the component-precision value ``x0``, then
  ``x0 + log(1 + y)`` for the small residual ``y = a e**-x0 - 1``, to second
  order.
- ``sin`` and ``cos``: reduction by ``k pi/2`` (three words), Taylor series on
  ``|r| <= pi/4``, and the quadrant from ``k mod 4``.

Constants are exact NumPy values hidden from XLA's algebraic simplifier, so
the functions run unchanged inside Pallas kernels. Accuracy is a few ``u**2``
on well-scaled arguments; the reductions lose accuracy for huge arguments
(``|x|`` beyond about ``2**(p/2)`` for ``sin``/``cos``).
"""

__all__ = ("cos", "exp", "expm1", "floor", "log", "log1p", "sin")

import functools
from decimal import Decimal, localcontext
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import lax

from .eft import two_prod, two_sum
from .ops import P, Pair, _fixup, add, mul, neg, sub

_LN2 = (
    "0.69314718055994530941723212145817656807550013436025"
    "5254120680009493393621969694715605863326996418687542"
)
_PIO2 = (
    "1.57079632679489661923132169163975144209858469968755"
    "2910487472296153908203143104499314017412671058533991"
)


@functools.cache
def _words(value: str, dtype: Any, n: int) -> tuple[Any, ...]:
    """`value` (a decimal string) as `n` component words, most significant first."""
    np_dtype = np.dtype(dtype)
    with localcontext() as ctx:
        ctx.prec = 120
        d, out = Decimal(value), []
        for _ in range(n):
            w = np_dtype.type(float(d))
            out.append(w)
            d -= Decimal(float(w))
    return tuple(out)


@functools.cache
def _inv_factorials(dtype: Any, n: int) -> tuple[tuple[Any, Any], ...]:
    """``1 / k!`` for ``k = 0 .. n`` as double words."""
    out = []
    with localcontext() as ctx:
        ctx.prec = 120
        f = Decimal(1)
        for k in range(n + 1):
            if k:
                f *= k
            out.append(_words(str(1 / f), dtype, 2))
    return tuple(out)


def _const(words: tuple[Any, ...], like: Any) -> Pair:
    """Return a constant double word shaped like `like`, hidden from folding."""
    hi, lo = lax.optimization_barrier((jnp.asarray(words[0]), jnp.asarray(words[1])))
    return P(jnp.broadcast_to(hi, like.shape), jnp.broadcast_to(lo, like.shape))


def _scalar(v: float, like: Any) -> Pair:
    return _const(_words(repr(float(v)), like.dtype, 2), like)


def _p(dtype: Any) -> int:
    return int(jnp.finfo(dtype).nmant) + 1


# Taylor lengths and exp's extra scaling, per significand precision.
_EXP = {11: (3, 4), 24: (5, 6), 53: (9, 9)}  # p -> (m squarings, degree)
_TRIG = {11: 9, 24: 17, 53: 29}  # p -> highest odd degree of sin


def _reduce(a: Pair, k: Any, c: tuple[Any, Any, Any]) -> Pair:
    """Return ``a - k (c1 + c2 + c3)`` for integral `k` (Cody-Waite)."""
    # NumPy words: `two_prod` splits them in NumPy, at trace time.
    c0, c1, c2 = (np.asarray(w, k.dtype) for w in c)
    r = sub(a, P(*two_prod(k, c0)))  # type: ignore[arg-type]
    r = sub(r, P(*two_prod(k, c1)))  # type: ignore[arg-type]
    return sub(r, P(k * c2))


def _pow2(j: Any) -> Any:
    """``2**j`` for integral `j` in the normal range, built from its bits."""
    dtype = j.dtype
    nmant, bias = int(jnp.finfo(dtype).nmant), int(jnp.finfo(dtype).maxexp) - 1
    itype = {2: jnp.int16, 4: jnp.int32, 8: jnp.int64}[np.dtype(dtype).itemsize]
    bits = (j.astype(itype) + bias) << nmant
    return lax.bitcast_convert_type(bits, dtype)


def _ldexp(x: Pair, k: Any) -> Pair:
    """``x * 2**k`` exactly, in two steps so ``2**k`` never overflows."""
    k1 = jnp.floor(k / 2)
    s1, s2 = _pow2(k1), _pow2(k - k1)
    return P(x.hi * s1 * s2, x.lo * s1 * s2)


def _expm1_parts(a: Pair) -> tuple[Any, Pair]:
    """``(k, s)`` with ``exp(a) = 2**k (1 + s)``."""
    dtype = a.hi.dtype
    m, degree = _EXP[_p(dtype)]
    ln2 = _words(_LN2, dtype, 3)
    k = jnp.floor(a.hi / jnp.asarray(ln2[0], dtype) + jnp.asarray(0.5, dtype))
    r = _reduce(a, k, ln2)
    scale = jnp.asarray(2.0**-m, dtype)
    r = P(r.hi * scale, r.lo * scale)
    coeffs = _inv_factorials(dtype, degree)
    s = _const(coeffs[degree], r.hi)
    for n in range(degree - 1, 0, -1):
        s = add(mul(s, r), _const(coeffs[n], r.hi))
    s = mul(s, r)
    two = _scalar(2.0, r.hi)
    for _ in range(m):
        s = mul(s, add(s, two))
    return k, s


def _clamp_k(a: Pair) -> Pair:
    """Keep the reduction in range; out-of-range results come from `_fixup`."""
    big = float(jnp.finfo(a.hi.dtype).maxexp) * 0.75
    hi = jnp.clip(a.hi, jnp.asarray(-big, a.hi.dtype), jnp.asarray(big, a.hi.dtype))
    return P(hi, jnp.where(hi == a.hi, a.lo, jnp.zeros_like(a.lo)))


def exp(a: Pair) -> Pair:
    """``exp(a)``."""
    k, s = _expm1_parts(_clamp_k(a))
    out = _ldexp(add(s, _scalar(1.0, s.hi)), k)
    return _fixup(out, jnp.exp(a.hi))


def expm1(a: Pair) -> Pair:
    """``exp(a) - 1``, accurate for small `a`."""
    k, s = _expm1_parts(_clamp_k(a))
    one = _ldexp(P(jnp.ones_like(k)), k).hi  # 2**k - 1 is exact as a pair
    out = add(P(*two_sum(one, -jnp.ones_like(one))), _ldexp(s, k))
    # The plain result for `_fixup`, from `exp`: Mosaic TPU has no `expm1`.
    naive = jnp.where(a.hi == 0, a.hi, jnp.exp(a.hi) - 1)
    return _fixup(out, naive)


def _log_step(x0: Any, y: Pair) -> Pair:
    """``x0 + log(1 + y)`` to second order in the small residual `y`."""
    half = jnp.asarray(-0.5, y.hi.dtype)
    return add(P(x0), add(y, mul(y, P(half * y.hi, half * y.lo))))


def log(a: Pair) -> Pair:
    """``log(a)``."""
    x0 = jnp.log(a.hi)
    ok = jnp.isfinite(x0)
    x0s = jnp.where(ok, x0, jnp.zeros_like(x0))
    y = sub(mul(a, exp(P(-x0s))), _scalar(1.0, x0))
    return _fixup(_log_step(x0s, y), x0)


def log1p(a: Pair) -> Pair:
    """``log(1 + a)``, accurate for small `a`."""
    x0 = jnp.log1p(a.hi)
    ok = jnp.isfinite(x0)
    x0s = jnp.where(ok, x0, jnp.zeros_like(x0))
    e, em = exp(P(-x0s)), expm1(P(-x0s))
    y = add(em, mul(a, e))
    return _fixup(_log_step(x0s, y), x0)


def _sincos(a: Pair) -> tuple[Pair, Pair]:
    dtype = a.hi.dtype
    pio2 = _words(_PIO2, dtype, 3)
    fin = jnp.isfinite(a.hi)
    a = P(jnp.where(fin, a.hi, 0), jnp.where(fin, a.lo, 0))
    k = jnp.floor(a.hi / jnp.asarray(pio2[0], dtype) + jnp.asarray(0.5, dtype))
    r = _reduce(a, k, pio2)
    r2 = mul(r, r)
    top = _TRIG[_p(dtype)]
    c = _inv_factorials(dtype, top + 1)

    def term(n: int) -> Pair:
        w = c[n] if n % 4 in (0, 1) else (-c[n][0], -c[n][1])
        return _const(w, r.hi)

    ps, pc = term(top), term(top + 1)
    for n in range(top - 2, 0, -2):
        ps = add(mul(ps, r2), term(n))
    for n in range(top - 1, -1, -2):
        pc = add(mul(pc, r2), term(n))
    s, cc = mul(ps, r), pc
    q = jnp.remainder(k, 4)

    def pick(v0: Pair, v1: Pair, v2: Pair, v3: Pair) -> Pair:
        def sel(f: str) -> Any:
            parts = [getattr(v, f) for v in (v0, v1, v2, v3)]
            out = jnp.where(q == 1, parts[1], parts[0])
            out = jnp.where(q == 2, parts[2], out)
            return jnp.where(q == 3, parts[3], out)

        return P(sel("hi"), sel("lo"))

    return pick(s, cc, neg(s), neg(cc)), pick(cc, neg(s), neg(cc), s)


def sin(a: Pair) -> Pair:
    """``sin(a)``."""
    return _fixup(_sincos(a)[0], jnp.sin(a.hi))


def cos(a: Pair) -> Pair:
    """``cos(a)``."""
    return _fixup(_sincos(a)[1], jnp.cos(a.hi))


def floor(a: Pair) -> Pair:
    """``floor(a)`` (exact)."""
    fh = jnp.floor(a.hi)
    fl = jnp.where(fh == a.hi, jnp.floor(a.lo), jnp.zeros_like(a.lo))
    s, e = two_sum(fh, fl)
    return P(jnp.where(fl == 0, fh, s), e)  # keeps floor(-0.0) == -0.0
