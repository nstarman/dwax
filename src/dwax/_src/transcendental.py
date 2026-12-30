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
- ``sin`` and ``cos``: reduction by ``k pi/2`` (three words), then one Taylor
  series on ``|r| <= pi/4``, of sine or cosine by the quadrant ``k mod 4``.
- ``erf`` and ``erfc``: the Maclaurin series of ``erf`` for ``|x| < 1/2``
  and, above, ``erfc(x) = exp(-x**2) erfcx(x)`` with ``erfcx`` from
  Weideman's rational expansion (see `erfc`).
- ``tan``: ``sin`` and ``cos`` of one reduced argument, and a division.

``log`` reduces by the exponent, ``log a = e ln2 + log1p(m - 1)`` with
``m`` in ``[sqrt(1/2), sqrt(2))``.

Constants are NumPy values rounded to two or three words and hidden from XLA's
algebraic simplifier, so the functions run unchanged inside Pallas kernels.
Accuracy is a few ``u**2``. ``sin`` and ``cos`` fall back to the plain
component value for ``|x|`` beyond ``2**(p-2)``.
"""

__all__ = (
    "cos",
    "erf",
    "erf_deriv",
    "erfc",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "log",
    "log1p",
    "log2",
    "logistic",
    "pow",
    "sin",
    "tan",
)

import functools
import math
from collections.abc import Sequence
from decimal import Decimal, localcontext
from typing import Any, TypeAlias

import jax.numpy as jnp
import numpy as np
from jax import lax

from .eft import fast_two_sum, get_two_prod_algorithm, split_bits, two_prod, two_sum
from .fence import fence
from .ops import P, Pair, _fixup, add, div, mul, neg, sqrt, sub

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


def _where(mask: Any, x: Pair, y: Pair) -> Pair:
    return P(jnp.where(mask, x.hi, y.hi), jnp.where(mask, x.lo, y.lo))


def _is_tiny(a: Pair) -> Any:
    """Whether ``|a| < u / 2``: an odd ``a + O(a**3)`` is then `a` to ``u**2``.

    Below it the general formulas would also lose ``lo`` to underflow.
    """
    return jnp.abs(a.hi) < jnp.asarray(2.0 ** (-_p(a.hi.dtype) - 1), a.hi.dtype)


# `_muladd` needs an exponent range like float32's: not float16's.
_MIN_LEAN_EXP = -100

# Series steps per XLA fusion. A fence costs compile and run time (on CPU, a
# conditional and the fusions around it), so not one per step; but a long
# series in one fusion is a kernel that XLA is slow to compile.
_FENCE_EVERY = 8

_Words: TypeAlias = Sequence[tuple[Any, Any]]

# Taylor lengths and exp's extra scaling, per significand precision.
_EXP = {8: (2, 4), 11: (3, 4), 24: (5, 6), 53: (9, 9)}  # p -> (m, degree)
_TRIG = {8: 7, 11: 9, 24: 17, 53: 29}  # p -> highest odd degree of sin


def _muladd(s: Pair, x: Pair, xs: tuple[Any, Any], c: Pair | None = None) -> Pair:
    """``s * x + c`` for the inside of a series; ``xs = split_bits(x.hi)``.

    `mul` then `add` without what a series never needs: no rescaling of the
    product near the ends of the dtype's range, no non-finite or signed-zero
    fix-up (the functions apply `_fixup` once, to their result), and one
    renormalisation instead of three. It is FMA-proof as `two_prod` is: every
    product that enters an error-free sum is exact. The error is a few
    ``u**2 (|s x| + |c|)``, plus an absolute one of the order of the smallest
    normal number where a partial product is flushed to zero.
    """
    if jnp.finfo(x.hi.dtype).minexp > _MIN_LEAN_EXP:
        # float16: partial products of ordinary values do underflow.
        out = mul(s, x)
        return out if c is None else add(out, c)
    if get_two_prod_algorithm() == "fma":
        p, pe = two_prod(s.hi, x.hi)
        e = pe + (s.hi * x.lo + s.lo * x.hi)
    else:
        (sh, sl), (xh, xl) = split_bits(s.hi), xs
        m, me = two_sum(sh * xl, sl * xh)
        p, pe = fast_two_sum(sh * xh, m)
        e = pe + ((me + sl * xl) + (s.hi * x.lo + s.lo * x.hi))
    if c is None:
        return P(*fast_two_sum(p, e))
    h, he = two_sum(c.hi, p)
    return P(*fast_two_sum(h, he + (e + c.lo)))


def _series(coeffs: _Words, x: Pair, bound: float, *alt: Any) -> Pair:
    """``sum_n coeffs[n] x**n`` for ``|x| <= bound``, by Horner's rule.

    `coeffs` are double words, lowest order first, and the sum must be of the
    order of ``coeffs[0]``. The high-order terms, each below ``u / 8`` of that,
    are summed in component precision: their rounding errors are of the order
    of ``u**2``. ``alt``, if given, is ``(mask, other)``: where `mask` is true
    the coefficients are `other`'s (as many, and of like size).
    """
    dtype = x.hi.dtype
    mask, other = alt or (None, coeffs)

    def coeff(n: int) -> Pair:
        c = _const(coeffs[n], x.hi)
        if mask is None:
            return c
        d = _const(other[n], x.hi)
        return P(jnp.where(mask, d.hi, c.hi), jnp.where(mask, d.lo, c.lo))

    # Terms n, n + 1, ... are below `tol`.
    tol = 2.0 ** (-_p(dtype) - 3) * abs(float(coeffs[0][0]))
    last = n = len(coeffs) - 1
    size = [
        max(abs(float(c[0])), abs(float(d[0])))
        for c, d in zip(coeffs, other, strict=True)
    ]
    while n > 1 and size[n - 1] * bound ** (n - 1) < tol:
        n -= 1
    s = coeff(last)
    if n < last:
        top = s.hi
        for i in range(last - 1, n - 1, -1):
            top = top * x.hi + coeff(i).hi
        s = P(top)
    xs = split_bits(x.hi)
    for i in range(n - 1, -1, -1):
        s = _muladd(s, x, xs, coeff(i))
        if i % _FENCE_EVERY == 0:
            s = fence(s)
    return s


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
    ln2 = _words(_LN2, dtype, 3)
    k = jnp.floor(a.hi / jnp.asarray(ln2[0], dtype) + jnp.asarray(0.5, dtype))
    return k, _expm1_reduced(_reduce(a, k, ln2))


def _expm1_reduced(r: Pair) -> Pair:
    """``exp(r) - 1`` for ``|r| <= ln(2) / 2``."""
    dtype = r.hi.dtype
    m, degree = _EXP[_p(dtype)]
    scale = jnp.asarray(2.0**-m, dtype)
    r = P(r.hi * scale, r.lo * scale)
    r = fence(r)
    bound = math.log(2) * 0.51 * 2.0**-m
    s = _series(_inv_factorials(dtype, degree)[1:], r, bound)
    s = fence(_muladd(s, r, split_bits(r.hi)))
    for _ in range(m):  # (1 + s)**2 - 1 = s**2 + 2 s
        s = _muladd(s, s, split_bits(s.hi), P(2 * s.hi, 2 * s.lo))
    return fence(s)


def _clamp_k(a: Pair, factor: float = 0.75) -> Pair:
    """Keep the reduction in range; out-of-range results come from `_fixup`."""
    big = float(jnp.finfo(a.hi.dtype).maxexp) * factor
    hi = jnp.clip(a.hi, jnp.asarray(-big, a.hi.dtype), jnp.asarray(big, a.hi.dtype))
    return P(hi, jnp.where(hi == a.hi, a.lo, jnp.zeros_like(a.lo)))


def exp(a: Pair) -> Pair:
    """``exp(a)``."""
    k, s = _expm1_parts(_clamp_k(a))
    out = _ldexp(add(s, _scalar(1.0, s.hi)), k)
    return _fixup(out, jnp.exp(a.hi))


def expm1(a: Pair) -> Pair:
    """``exp(a) - 1``, accurate for small `a`."""
    dtype = a.hi.dtype
    k, s = _expm1_parts(_clamp_k(a))
    # 2**k - 1 is exact as a pair while 2**k is finite; past that, 1 is
    # negligible next to exp(a), which is formed as in `exp`.
    big = k >= jnp.asarray(_p(dtype) + 2, dtype)
    ks = jnp.where(big, jnp.zeros_like(k), k)
    one = _ldexp(P(jnp.ones_like(k)), ks).hi
    small = add(P(*two_sum(one, -jnp.ones_like(one))), _ldexp(s, ks))
    large = sub(_ldexp(add(s, _scalar(1.0, s.hi)), k), _scalar(1.0, s.hi))
    out = P(jnp.where(big, large.hi, small.hi), jnp.where(big, large.lo, small.lo))
    # Below u**2, expm1(a) is a to u**2; the series' scaling would flush lo.
    tiny = jnp.abs(a.hi) < jnp.asarray(2.0 ** (-2 * _p(dtype)), dtype)
    out = P(jnp.where(tiny, a.hi, out.hi), jnp.where(tiny, a.lo, out.lo))
    # The plain result for `_fixup`, from `exp`: Mosaic TPU has no `expm1`.
    naive = jnp.where(a.hi == 0, a.hi, jnp.exp(a.hi) - 1)
    return _fixup(out, naive)


def exp2(a: Pair) -> Pair:
    """``2**a``, as ``2**k exp(r ln 2)`` with ``a = k + r``: exact for integers.

    The reduction is exact, so the error does not grow with ``|a|``.
    """
    c = _clamp_k(a, 1.5)  # 2**k is past both ends of the range by then
    k = jnp.floor(c.hi + jnp.asarray(0.5, c.hi.dtype))
    r = sub(c, P(k))
    s = _expm1_reduced(mul(r, _const(_words(_LN2, k.dtype, 2), k)))
    out = _ldexp(add(s, _scalar(1.0, k)), k)
    return _fixup(out, jnp.where(jnp.isnan(a.hi), a.hi, out.hi))


def logistic(a: Pair) -> Pair:
    """``1 / (1 + exp(-a))``, a few ``u**2``.

    With ``e = exp(-|a|)`` (at most 1, so it cannot overflow), the result is
    ``1 / (1 + e)`` for ``a >= 0`` and ``e / (1 + e)`` for ``a < 0``: no
    cancellation on either side, and the relative accuracy of `exp` carries
    over to results near zero.
    """
    neg_a = a.hi < 0
    m = P(jnp.where(neg_a, a.hi, -a.hi), jnp.where(neg_a, a.lo, -a.lo))
    e = exp(m)
    one = _scalar(1.0, a.hi)
    den = add(one, e)
    num = P(jnp.where(neg_a, e.hi, one.hi), jnp.where(neg_a, e.lo, one.lo))
    naive = 1 / (1 + jnp.exp(-a.hi))
    return _fixup(div(num, den), naive)


def _log_step(x0: Any, y: Pair) -> Pair:
    """``x0 + log(1 + y)`` to second order in the small residual `y`."""
    half = jnp.asarray(-0.5, y.hi.dtype)
    return add(P(x0), add(y, mul(y, P(half * y.hi, half * y.lo))))


def _exponent(x: Any) -> Any:
    """``e`` with ``x * 2**-e`` in ``[sqrt(1/2), sqrt(2))``, for normal `x`."""
    dtype = x.dtype
    fi = jnp.finfo(dtype)
    nmant, bias = int(fi.nmant), int(fi.maxexp) - 1
    itype = {2: jnp.int16, 4: jnp.int32, 8: jnp.int64}[np.dtype(dtype).itemsize]
    bits = lax.bitcast_convert_type(jnp.abs(x), itype)
    e = ((bits >> nmant) - bias).astype(dtype)  # x = m 2**e, m in [1, 2)
    m = lax.bitcast_convert_type((bits & ((1 << nmant) - 1)) | (bias << nmant), dtype)
    return jnp.where(m >= np.sqrt(2.0).astype(dtype), e + 1, e)


def _log_reduce(a: Pair, x0: Any) -> tuple[Any, Pair]:
    """``(e, m - 1)`` with ``a = m 2**e``, ``m ~ 1``, for finite positive `a`."""
    ok = jnp.isfinite(x0) & (a.hi > 0)
    hi = jnp.where(ok, a.hi, jnp.ones_like(a.hi))
    e = _exponent(hi)
    m = _ldexp(P(hi, jnp.where(ok, a.lo, jnp.zeros_like(a.lo))), -e)
    # m - 1 is exact (Sterbenz), and log1p's small-argument path keeps the
    # relative accuracy of results near zero (a near 1).
    return e, fence(sub(m, _scalar(1.0, m.hi)))


def _add_eln2(e: Any, x: Pair) -> Pair:
    """``e ln 2 + x`` for integral `e`."""
    c0, c1, c2 = (np.asarray(w, e.dtype) for w in _words(_LN2, e.dtype, 3))
    eln2 = add(P(*two_prod(e, c0)), P(*two_prod(e, c1)))  # type: ignore[arg-type]
    return add(add(eln2, P(e * c2)), x)


def log(a: Pair) -> Pair:
    """``log(a)``, as ``e ln 2 + log(m)`` with ``a = m 2**e``, ``m ~ 1``."""
    x0 = jnp.log(a.hi)
    e, y = _log_reduce(a, x0)
    return _fixup(_add_eln2(e, _log1p_small(y)), x0)


def ln2_words(dtype: Any) -> tuple[Any, Any]:
    """``ln 2`` as two words of `dtype`, most significant first."""
    hi, lo, *_ = _words(_LN2, dtype, 2)
    return hi, lo


def third_words(dtype: Any) -> tuple[Any, Any]:
    """``1 / 3`` as two words of `dtype`, most significant first."""
    hi, lo, *_ = _words("0." + 60 * "3", dtype, 2)
    return hi, lo


@functools.cache
def _inv_ln2() -> str:
    with localcontext() as ctx:
        ctx.prec = 120
        return str(1 / Decimal(_LN2))


def log2(a: Pair) -> Pair:
    """``log2(a)``, as ``e + log(m) / ln 2``: exact for powers of two."""
    x0 = jnp.log2(a.hi)
    e, y = _log_reduce(a, x0)
    lm = _log1p_small(y)
    out = add(P(e), mul(lm, _const(_words(_inv_ln2(), a.hi.dtype, 2), lm.hi)))
    return _fixup(out, x0)


def _log1p_small(a: Pair) -> Pair:
    """``log(1 + a)`` for ``|a| < 1/2``: ``x0 + log(1 + y)``, ``y`` tiny."""
    x0 = jnp.log1p(a.hi)
    # y = (1 + a) exp(-x0) - 1, from one expm1.
    em = fence(expm1(P(-x0)))
    y = fence(add(em, mul(a, add(em, _scalar(1.0, x0)))))
    return _log_step(x0, y)


def log1p(a: Pair) -> Pair:
    """``log(1 + a)``, accurate for small `a`.

    ``e ln 2 + log(1 + y)`` with ``y = a`` and ``e = 0`` for ``|a| < 1/2``, and
    otherwise ``1 + y = m`` from ``1 + a = m 2**e`` as in `log` (``1 + a`` is
    exact enough: ``1 + a.hi`` is exact near -1).
    """
    x0 = jnp.log1p(a.hi)
    small = jnp.abs(a.hi) < jnp.asarray(0.5, a.hi.dtype)
    out, b0 = _log_of_1p(a, small, add(_scalar(1.0, a.hi), a), 0)
    # Near -1 the plain log1p is -inf even where 1 + a > 0, so take log's.
    return _fixup(out, jnp.where(small, x0, b0))


def _log_of_1p(a: Pair, small: Any, b: Pair, shift: Any) -> tuple[Pair, Any]:
    """``log(1 + a)`` where `small`, else ``log(b 2**shift)``, and ``log(b.hi)``."""
    b0 = jnp.log(b.hi)
    e, y = _log_reduce(b, b0)
    e = jnp.where(small, 0, e + shift)
    return _add_eln2(e, _log1p_small(fence(_where(small, a, y)))), b0


def pow(a: Pair, b: Pair) -> Pair:  # mirrors lax.pow
    """Return ``a ** b`` as ``exp(b log|a|)``, the QD library's ``pow``.

    `log` and `exp` are each good to a few ``u**2``, but `exp` turns the
    absolute error of its argument into relative error, so the result is
    good to about ``(few + |b ln a|) u**2``: a few ``u**2`` while the result
    is within a few powers of ``e`` of 1, about ``100 u**2`` near the ends
    of float32's range. A negative `a` is allowed when `b` is an integer
    (the sign from its parity) and gives NaN otherwise, as in `jax.lax.pow`;
    ``a ** 0`` is 1 for every `a`.
    """
    fin = jnp.isfinite(a.hi)
    mag = P(jnp.abs(a.hi), jnp.where(a.hi < 0, -a.lo, a.lo))
    out = exp(mul(b, log(mag)))
    whole = (jnp.floor(b.hi) == b.hi) & (jnp.floor(b.lo) == b.lo)
    odd = whole & _is_odd(b)
    flip = (a.hi < 0) & odd
    out = P(jnp.where(flip, -out.hi, out.hi), jnp.where(flip, -out.lo, out.lo))
    # The plain power settles inf, NaN, zero and negative bases with a
    # fractional exponent (NaN); b == 0, a == 1 and (-1) ** (+-inf) give
    # exactly 1. It cannot see an exponent whose fraction is only in lo, so
    # that NaN is explicit.
    naive = jnp.power(a.hi, b.hi)
    frac_lo = fin & (a.hi < 0) & jnp.isfinite(b.hi) & ~whole
    naive = jnp.where(frac_lo, jnp.nan, naive)
    out = _fixup(
        out, jnp.where(fin & (a.hi != 0) & ((a.hi > 0) | whole), out.hi, naive)
    )
    unit = (a.hi == 1) | ((a.hi == -1) & jnp.isinf(b.hi))
    one = (b.hi == 0) | (unit & (a.lo == 0))
    return P(jnp.where(one, 1, out.hi), jnp.where(one, 0, out.lo))


def _sin_shifted(a: Pair, shift: int) -> Pair:
    """``sin(a + shift pi/2)``: `sin` for ``shift = 0``, `cos` for 1."""
    dtype = a.hi.dtype
    fin = jnp.isfinite(a.hi)
    k, r = _reduce_pio2(P(jnp.where(fin, a.hi, 0), jnp.where(fin, a.lo, 0)))
    r2 = fence(_muladd(r, r, split_bits(r.hi)))
    # sin(r) = r S(r**2) or cos(r) = C(r**2), by the quadrant. One series whose
    # coefficients are chosen per element, not both series and then a choice.
    q = _mod(k + shift, 4)
    odd = (q == 1) | (q == 3)
    c = _inv_factorials(dtype, _TRIG[_p(dtype)])
    signed = [w if n % 4 in (0, 1) else (-w[0], -w[1]) for n, w in enumerate(c)]
    bound = (0.26 * math.pi) ** 2
    s = _series(signed[1::2], r2, bound, odd, signed[0::2])
    s = mul(s, P(jnp.where(odd, 1, r.hi), jnp.where(odd, 0, r.lo)))
    flip = q >= 2
    return P(jnp.where(flip, -s.hi, s.hi), jnp.where(flip, -s.lo, s.lo))


def _sincos_reduced(r: Pair) -> tuple[Pair, Pair]:
    """``(sin r, cos r)`` for ``|r| <= pi/4``: one series and a square root.

    ``cos r = sqrt(1 - sin(r)**2)`` is well conditioned there, as
    ``sin(r)**2 <= 1/2``.
    """
    dtype = r.hi.dtype
    r2 = fence(_muladd(r, r, split_bits(r.hi)))
    c = _inv_factorials(dtype, _TRIG[_p(dtype)])[1::2]
    signed = [(-w[0], -w[1]) if n % 2 else w for n, w in enumerate(c)]
    s = fence(mul(_series(signed, r2, (0.26 * math.pi) ** 2), r))
    return s, fence(sqrt(sub(_scalar(1.0, r.hi), mul(s, s))))


def _reduce_pio2(a: Pair) -> tuple[Any, Pair]:
    """``(k, r)`` with ``a = k pi/2 + r`` and ``|r| <= pi/4``."""
    dtype = a.hi.dtype
    pio2 = _words(_PIO2, dtype, 3)
    k = jnp.floor(a.hi / jnp.asarray(pio2[0], dtype) + jnp.asarray(0.5, dtype))
    return k, fence(_reduce(a, k, pio2))


def _trig_fallback(a: Pair, out: Pair, naive: Any) -> Pair:
    # Past 2**(p - 2) the reduction integer k is no longer exact in a word, so
    # the reduction fails; fall back to the plain component-precision value.
    limit = jnp.asarray(2.0 ** (_p(a.hi.dtype) - 2), a.hi.dtype)
    big = jnp.abs(a.hi) >= limit
    out = P(jnp.where(big, naive, out.hi), jnp.where(big, 0, out.lo))
    return _fixup(out, naive)


def sin(a: Pair) -> Pair:
    """``sin(a)``. Plain component precision for ``|a| >= 2**(p - 2)``."""
    return _trig_fallback(a, _sin_shifted(a, 0), jnp.sin(a.hi))


def cos(a: Pair) -> Pair:
    """``cos(a)``. Plain component precision for ``|a| >= 2**(p - 2)``."""
    return _trig_fallback(a, _sin_shifted(a, 1), jnp.cos(a.hi))


def tan(a: Pair) -> Pair:
    """``tan(a)``. Plain component precision for ``|a| >= 2**(p - 2)``."""
    fin = jnp.isfinite(a.hi)
    k, r = _reduce_pio2(P(jnp.where(fin, a.hi, 0), jnp.where(fin, a.lo, 0)))
    s, c = _sincos_reduced(r)
    odd = _mod(k, 2) == 1  # tan(r + pi/2) = -cos(r) / sin(r)
    out = div(_where(odd, neg(c), s), _where(odd, s, c))
    return _trig_fallback(a, out, jnp.tan(a.hi))


# ---------------------------------------------------------------------------
# erf and erfc

# p -> number of terms of Weideman's expansion: the fewest that keep its
# relative error on [1/2, inf) below about u**2 / 4 (measured with mpmath).
_WEIDEMAN = {8: 10, 11: 14, 24: 34, 53: 78}


def _dec_sincos(x: Decimal) -> tuple[Decimal, Decimal]:
    """``(sin x, cos x)`` for ``|x| <= pi``, by Taylor series (trace time only)."""
    s, c, term, n = Decimal(0), Decimal(0), Decimal(1), 0
    while abs(term) > Decimal(10) ** -100:  # term = x**n / n!
        if n % 4 == 0:
            c += term
        elif n % 4 == 1:
            s += term
        elif n % 4 == 2:
            c -= term
        else:
            s -= term
        n += 1
        term = term * x / n
    return s, c


@functools.cache
def _erf_consts(dtype: Any) -> tuple[Any, ...]:
    """Coefficients for `erf` and `erfc` as double words, computed once."""
    p = _p(dtype)
    with localcontext() as ctx:
        ctx.prec = 80
        pi = 2 * Decimal(_PIO2)
        rsqpi = 1 / pi.sqrt()
        # Maclaurin: erf x = x sum_n c_n (x**2)**n, c_n = 2/sqrt(pi) (-1)**n /
        # (n! (2n + 1)); on |x| < 1/2 stop once 4**-n c_n is below u**2 / 16.
        mac, f, n = [], Decimal(1), 0
        while True:
            c = 2 * rsqpi / (f * (2 * n + 1))
            mac.append(_words(str(c if n % 2 == 0 else -c), dtype, 2))
            if c / Decimal(4) ** n < Decimal(2) ** (-2 * p - 4):
                break
            n += 1
            f *= n
        # Weideman (1994): with Z = (L - x) / (L + x),
        #   erfcx(x) = 2 sum_{n<N} a_{n+1} Z**n / (L + x)**2 + 1 / (sqrt(pi) (L + x)),
        # a_n the Fourier coefficients of (L**2 + t**2) exp(-t**2) under
        # t = L tan(theta / 2), sampled at theta_k = k pi / M, M = 2N. L is his
        # sqrt(N / sqrt(2)), rounded to a word; the expansion holds for any
        # L > 0, and the coefficients are computed for the rounded value.
        big_n = _WEIDEMAN[p]
        m = 2 * big_n
        lw = np.dtype(dtype).type(math.sqrt(big_n / math.sqrt(2)))
        ell = Decimal(float(lw))
        fk = {}
        for k in range(-m + 1, m):
            sn, cs = _dec_sincos(k * pi / (2 * m))
            t = ell * sn / cs
            fk[k] = (-t * t).exp() * (ell * ell + t * t)  # f(theta_M = pi) = 0
        # cosj[j] = cos(j pi / m - pi), an argument within [-pi, pi)
        cosj = [_dec_sincos(j * pi / m - pi)[1] for j in range(2 * m)]
        weid = []
        for n in range(1, big_n + 1):
            # cos(n k pi / m) = -cos((n k mod 2m) pi / m - pi)
            a = -sum(v * cosj[(n * k) % (2 * m)] for k, v in fk.items()) / (2 * m)
            weid.append(_words(str(a), dtype, 2))
        return (
            tuple(mac),
            lw,
            tuple(weid),
            _words(str(rsqpi), dtype, 2),
            _words(str(2 * rsqpi), dtype, 2),
        )


def _sq_limit(dtype: Any) -> float:
    """``|x|`` beyond which ``exp(-x**2)`` is below every normal number."""
    return math.sqrt(0.75 * float(jnp.finfo(dtype).maxexp))


def _exp_neg_sq(a: Pair) -> Pair:
    """``exp(-a**2)``, with ``a**2`` carried to about ``u**3`` (relative).

    The error of ``exp(-y)`` is ``|y|`` times the absolute error of ``y``, so
    ``a**2`` as one rounded double word would cost ``a**2 u**2``. Instead
    ``hi**2`` and ``2 hi lo`` come from TwoProduct exactly, are summed into a
    double word ``(h, h2)`` plus a leftover word ``e3``, and
    ``exp(-a**2) = exp(-(h + h2)) (1 - e3)``. Past `_sq_limit` the plain value
    (a subnormal or zero) is returned.
    """
    dtype = a.hi.dtype
    lim = jnp.asarray(_sq_limit(dtype), dtype)
    ok = jnp.abs(a.hi) <= lim
    hi = jnp.where(ok, a.hi, lim)
    lo = jnp.where(ok, a.lo, jnp.zeros_like(a.lo))
    p1, p2 = two_prod(hi, hi)
    q1, q2 = two_prod(hi + hi, lo)
    s, e1 = two_sum(p2, q1)
    h, e2 = two_sum(p1, s)
    h2, e3 = two_sum(e2, e1 + q2 + lo * lo)
    e = exp(neg(P(*two_sum(h, h2))))
    out = add(e, P(-e.hi * e3))
    naive = jnp.exp(-(a.hi * a.hi))
    return P(jnp.where(ok, out.hi, naive), jnp.where(ok, out.lo, jnp.zeros_like(lo)))


def erf_deriv(a: Pair) -> Pair:
    """``2 / sqrt(pi) exp(-a**2)``, the derivative of `erf`."""
    e = _exp_neg_sq(a)
    return mul(e, _const(_erf_consts(a.hi.dtype)[4], e.hi))


def _erf_parts(a: Pair) -> tuple[Any, Pair, Pair, Pair]:
    """Return ``(small, erf(a), erfc(|a|), exp(-a**2))``.

    ``small`` is ``|a| < 1/2``; ``erf(a)`` is valid there and the other two
    elsewhere (for ``|a|`` up to `_sq_limit`).
    """
    dtype = a.hi.dtype
    mac, lw, weid, rsqpi, _ = _erf_consts(dtype)
    zero, half = jnp.zeros_like(a.hi), jnp.asarray(0.5, dtype)
    small = jnp.abs(a.hi) < half
    # Maclaurin series on the small arguments (0 elsewhere).
    xs = fence(P(jnp.where(small, a.hi, zero), jnp.where(small, a.lo, zero)))
    t = fence(mul(xs, xs))
    m = fence(mul(_series(mac, t, 0.25), xs))
    # Weideman's expansion on |a|, clamped to [1/2, _sq_limit].
    lim = jnp.asarray(_sq_limit(dtype), dtype)
    neg_a = a.hi < 0
    xh, xl = jnp.abs(a.hi), jnp.where(neg_a, -a.lo, a.lo)
    xh, xl = jnp.where(small, half, xh), jnp.where(small, zero, xl)
    big = xh > lim
    x = fence(P(jnp.where(big, lim, xh), jnp.where(big, zero, xl)))
    # Not ``lw * 0``: older `ml_dtypes` widen that to float32 for bfloat16.
    ell = _const((lw, np.zeros_like(lw)), x.hi)
    lpx = add(ell, x)
    z = fence(div(sub(ell, x), lpx))
    w = _series(weid, z, (float(lw) - 0.5) / (float(lw) + 0.5))
    w = div(add(div(add(w, w), lpx), _const(rsqpi, z.hi)), lpx)
    e = _exp_neg_sq(x)
    return small, m, fence(mul(e, w)), e


def erf(a: Pair) -> Pair:
    """``erf(a)``, a few ``u**2`` relative, near 0 included.

    The Maclaurin series (DLMF 7.6.1) for ``|a| < 1/2``, else
    ``sign(a) (1 - erfc(|a|))`` with `erfc` as there.
    """
    small, m, w, _ = _erf_parts(a)
    one = _scalar(1.0, a.hi)
    big = sub(one, w)
    big = P(jnp.where(a.hi < 0, -big.hi, big.hi), jnp.where(a.hi < 0, -big.lo, big.lo))
    out = P(jnp.where(small, m.hi, big.hi), jnp.where(small, m.lo, big.lo))
    naive = lax.erf(a.hi)
    fin = jnp.isfinite(a.hi)
    out = P(jnp.where(fin, out.hi, naive), jnp.where(fin, out.lo, 0))
    return _fixup(out, naive)


def erfc(a: Pair) -> Pair:
    """``erfc(a) = 1 - erf(a)``, a few ``u**2`` relative, tails included.

    For ``|a| >= 1/2``, ``erfc(|a|) = exp(-a**2) erfcx(|a|)``: ``exp(-a**2)``
    from `_exp_neg_sq` and the scaled function ``erfcx`` from the rational
    expansion of J. A. C. Weideman, "Computation of the complex error
    function", SIAM Journal on Numerical Analysis 31(5), 1497-1518 (1994),
    at ``z = i|a|``, where it is real and well conditioned (no cancellation).
    Negative `a` takes ``2 - erfc(|a|)``; ``|a| < 1/2`` takes ``1 - erf(a)``
    from the Maclaurin series. Results below the smallest normal number are
    the plain component value with ``lo = 0``.
    """
    small, m, w, _ = _erf_parts(a)
    one, two = _scalar(1.0, a.hi), _scalar(2.0, a.hi)
    neg_a = a.hi < 0
    left = sub(two, w)
    big = P(jnp.where(neg_a, left.hi, w.hi), jnp.where(neg_a, left.lo, w.lo))
    near = sub(one, m)
    out = P(jnp.where(small, near.hi, big.hi), jnp.where(small, near.lo, big.lo))
    naive = lax.erfc(a.hi)
    keep = jnp.isfinite(a.hi) & (naive >= jnp.finfo(a.hi.dtype).tiny)
    out = P(jnp.where(keep, out.hi, naive), jnp.where(keep, out.lo, 0))
    return _fixup(out, naive)


def floor(a: Pair) -> Pair:
    """``floor(a)`` (exact)."""
    fh = jnp.floor(a.hi)
    fl = jnp.where(fh == a.hi, jnp.floor(a.lo), jnp.zeros_like(a.lo))
    s, e = two_sum(fh, fl)
    fin = jnp.isfinite(fh)
    # Keeps floor(-0.0) == -0.0, and lo = 0 for inf and NaN.
    return P(jnp.where(fl == 0, fh, s), jnp.where(fin, e, jnp.zeros_like(e)))


def _mod(x: Any, n: int) -> Any:
    """``x mod n``, exact for integer-valued `x` and `n` a power of 2.

    Not `jnp.remainder`: Pallas's Mosaic GPU backend cannot lower it on floats.
    """
    return x - n * jnp.floor(x / n)


def _is_odd(n: Pair) -> Any:
    """Whether the integer `n` is odd."""
    return _mod(_mod(n.hi, 2) + _mod(n.lo, 2), 2) == 1
