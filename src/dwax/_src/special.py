# Copyright (c) 2026, Nathaniel Starkman.
"""The inverse error function and the gamma functions on ``(hi, lo)`` pairs.

- ``erfinv``: one second-order correction of a component-precision root, from
  the double-word ``erf`` or, for ``|x| >= 1/2``, ``erfc`` against ``1 - |x|``.
- ``gammaln``, ``digamma`` and ``trigamma``: the Taylor series about 2 for
  arguments near it, recurrence to reach it, Stirling's series for large
  arguments and the reflection formulas for negative ones.

Accuracy is a few ``u**2``, relative except near a zero of the function that is
not at a representable point (see `gammaln` and `digamma`).
"""

__all__ = ("digamma", "erfinv", "gammaln", "trigamma")

import functools
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

import jax.numpy as jnp
from jax import lax

from .eft import split_bits
from .elementary import round_even
from .fence import fence
from .ops import P, Pair, add, div, mul, neg, sub
from .transcendental import (
    _PIO2,
    _const,
    _erf_parts,
    _is_tiny,
    _muladd,
    _p,
    _scalar,
    _series,
    _sincos_reduced,
    _where,
    _words,
    log,
)

# ---------------------------------------------------------------------------
# erfinv


@functools.cache
def _sqrt_pi(dtype: Any) -> tuple[Any, Any]:
    """``(2 / sqrt(pi), sqrt(pi) / 2)`` as double words."""
    with localcontext() as ctx:
        ctx.prec = 80
        half = (2 * Decimal(_PIO2)).sqrt() / 2
        return _words(str(1 / half), dtype, 2), _words(str(half), dtype, 2)


def _erfcinv_guess(c: Any) -> Any:
    """``erfc**-1(c)`` for ``0 < c <= 1/2``, to about component precision.

    Winitzki's elementary approximation ("A handy approximation for the error
    function and its inverse", 2008), good to a few parts in a thousand, then
    two steps of Halley's iteration on ``log erfc(y) = log c``, which is close
    to a parabola in `y` however small `c` is.
    """
    a = 0.147
    ell = -(jnp.log(c) + jnp.log1p(1 - c))  # -log(1 - x**2) for x = 1 - c
    b = 2 / (math.pi * a) - ell / 2
    y = jnp.sqrt(jnp.sqrt(b * b + ell / a) - b)
    for _ in range(2):
        w = lax.erfc(y)
        h = (2 / math.sqrt(math.pi)) * jnp.exp(-y * y) / w  # -(log erfc)'
        t = jnp.log(w / c) / h
        y = y + t / (1 + t * (h - 2 * y) / 2)
    return y


def erfinv(a: Pair) -> Pair:
    """``erf**-1(a)``, a few ``u**2`` relative, near 0 and near ``+-1`` included.

    With ``y`` the component-precision root, ``t`` its residual over
    ``erf'(y)``, the root is ``y + t + y t**2`` to third order. The residual is
    ``|a| - erf(y)`` for ``|a| < 1/2``, else ``erfc(y) - (1 - |a|)``, so that it
    sees all of ``1 - |a|``, however close to 1 `a` is. Where ``1 - |a|`` is
    below the smallest normal number the result is infinite, as at 1.
    """
    dtype = a.hi.dtype
    left = a.hi < 0
    x = _where(left, neg(a), a)
    c = fence(sub(_scalar(1.0, x.hi), x))
    inside = c.hi >= jnp.finfo(dtype).tiny
    central = x.hi < jnp.asarray(0.5, dtype)
    y0 = jnp.where(
        central,
        lax.erf_inv(jnp.where(central, x.hi, 0)),
        _erfcinv_guess(jnp.where(inside & ~central, c.hi, jnp.asarray(0.5, dtype))),
    )
    small, m, w, e = _erf_parts(P(y0))
    # `erf` is good for y < 1/2 and `erfc` above, and either serves in between
    # (|a| near 1/2 has y near 0.477).
    resid = _where(small, sub(x, m), sub(w, c))
    near = jnp.exp(-y0 * y0)
    slope = _where(small, P(near), e)
    two_rsqpi, half_sqpi = _sqrt_pi(dtype)
    t = fence(div(resid, mul(slope, _const(two_rsqpi, y0))))
    y = add(P(y0), add(t, P(y0 * t.hi * t.hi)))
    y = _where(_is_tiny(x), mul(x, _const(half_sqpi, y0)), y)
    y = _where(left, neg(y), y)
    # 1 - |a| is 0 at the poles, negative or NaN outside the domain.
    edge = jnp.where(c.hi >= 0, jnp.where(left, -jnp.inf, jnp.inf), jnp.nan)
    return P(
        jnp.where(inside, y.hi, edge.astype(dtype)),
        jnp.where(inside, y.lo, jnp.zeros_like(y.lo)),
    )


# ---------------------------------------------------------------------------
# The gamma functions

_EULER = "0.57721566490153286060651209008240243104215933593992359880576723488486772677"

# p -> where Stirling's series takes over: far enough out that its terms get
# below u**2 before they start to grow.
_STIRLING = {8: 4, 11: 5, 24: 8, 53: 17}


@functools.cache
def _bernoulli(n: int) -> tuple[Fraction, ...]:
    """Return the Bernoulli numbers ``B_2, B_4, ..., B_2n``."""
    b = [Fraction(1)]
    for m in range(1, 2 * n + 1):
        b.append(-sum(math.comb(m + 1, k) * b[k] for k in range(m)) / Fraction(m + 1))
    return tuple(b[2::2])


def _dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / f.denominator


def _zeta_m1(k: int) -> Decimal:
    """``zeta(k) - 1`` by Euler-Maclaurin summation from 20 (trace time only)."""
    n = Decimal(20)
    s = sum((Decimal(j) ** -k for j in range(2, 20)), Decimal(0))
    s += n ** (1 - k) / (k - 1) + n**-k / 2
    rising = Decimal(k)  # k (k + 1) ... (k + 2i - 2) / (2i)!, from i = 1
    rising /= 2
    for i, b in enumerate(_bernoulli(25), 1):
        s += _dec(b) * rising * n ** (1 - k - 2 * i)
        rising *= Decimal((k + 2 * i - 1) * (k + 2 * i))
        rising /= (2 * i + 1) * (2 * i + 2)
    return s


@functools.cache
def _taylor_at_2(dtype: Any, order: int) -> Any:
    """Taylor coefficients about 2, from ``psi(2) = 1 - gamma`` up.

    Of ``gammaln(2 + z) / z`` for ``order = 0`` (DLMF 5.7.3), and of
    ``digamma(2 + z)`` for ``order = 1``; for ``|z| <= 1/2``.
    """
    p, out, k = _p(dtype), [], 2
    with localcontext() as ctx:
        ctx.prec = 60
        c = 1 - Decimal(_EULER)
        while abs(c) > Decimal(2) ** (k - 2 * p - 6):
            out.append(_words(str(c), dtype, 2))
            c = (-1) ** k * _zeta_m1(k) / (1 if order else k)
            k += 1
    return tuple(out)


@functools.cache
def _stirling(dtype: Any, order: int) -> Any:
    """Coefficients of Stirling's series in ``1 / x**2`` (DLMF 5.11.1).

    ``B_2k`` over ``2k (2k - 1)``, ``2k`` and 1, for ``x`` times the remainder
    of ``gammaln``, for ``digamma`` and for ``trigamma``.
    """
    p, x, out = _p(dtype), _STIRLING[_p(dtype)], []
    with localcontext() as ctx:
        ctx.prec = 60
        for k, b in enumerate(_bernoulli(30), 1):
            c = _dec(b) / (2 * k * (2 * k - 1), 2 * k, 1)[order]
            out.append(_words(str(c), dtype, 2))
            if abs(c) / Decimal(x) ** (2 * k) < Decimal(2) ** (-2 * p - 5):
                break
        return tuple(out)


@functools.cache
def _pi_words(dtype: Any) -> Any:
    # Doubled as a decimal: older `ml_dtypes` widen ``2 * bfloat16`` to float32.
    with localcontext() as ctx:
        ctx.prec = 80
        return _words(str(2 * Decimal(_PIO2)), dtype, 2)


@functools.cache
def _half_log_2pi_m1(dtype: Any) -> Any:
    """``(log(2 pi) - 1) / 2``."""
    with localcontext() as ctx:
        ctx.prec = 80
        return _words(str(((4 * Decimal(_PIO2)).ln() - 1) / 2), dtype, 2)


def _stirling_series(x: Pair, order: int) -> tuple[Pair, Pair]:
    """``(1 / x, 1 / x**2 times the series)`` for ``x >= _STIRLING``."""
    r = fence(div(_scalar(1.0, x.hi), x))
    r2 = fence(mul(r, r))
    bound = 1.0 / _STIRLING[_p(x.hi.dtype)] ** 2
    return r, mul(r2, _series(_stirling(x.hi.dtype, order), r2, bound))


def _recur(w: Pair, *, deriv: bool) -> tuple[Any, Any, Pair, Pair, Pair]:
    """Bring `w`, above -1/2, to ``2 + z`` with ``|z| <= 1/2``.

    Return ``(big, up, z, q, dq)``. Where `big`, ``q = w`` is for Stirling's
    series. Elsewhere ``Gamma(w) = Gamma(2 + z) / q`` where `up`, else
    ``Gamma(2 + z) q``, with `q` a product of ``w + i``, and `dq` its derivative
    (if `deriv`).
    """
    dtype = w.hi.dtype
    top = _STIRLING[_p(dtype)]
    one, zero = _scalar(1.0, w.hi), P(jnp.zeros_like(w.hi))
    big = w.hi >= top
    x = _where(big, one, w)
    k = jnp.floor(x.hi + jnp.asarray(0.5, dtype))  # 2 + z = w - k + 2
    z = fence(sub(x, P(k)))
    up = k < 2
    # w (w + 1) for k = 0, w for k = 1, and (w - 1) ... (w - k + 2) above.
    q = _where(big | up, w, one)
    dq = _where(up, one, zero)
    for i in range(1, top - 1):
        f = add(x, _scalar(float(-i), x.hi))
        use = ~big & (k >= i + 2)
        if i == 1:
            f = _where(k == 0, add(x, one), f)
            use = use | (k == 0)
        f = _where(use, f, one)
        fs = split_bits(f.hi)
        if deriv:
            dq = _muladd(dq, f, fs, _where(use, q, zero))
        q = _muladd(q, f, fs)
        if i % 4 == 0:
            q, dq = fence(q), fence(dq)
    return big, up, z, fence(q), fence(dq)


def _gammaln_right(w: Pair) -> Pair:
    """``log|Gamma(w)|`` for ``w > -1/2``."""
    dtype = w.hi.dtype
    big, up, z, q, _ = _recur(w, deriv=False)
    lq = fence(log(_where(q.hi < 0, neg(q), q)))
    t = fence(mul(z, _series(_taylor_at_2(dtype, 0), z, 0.5)))
    near = add(t, _where(up, neg(lq), lq))
    # Stirling: (w - 1/2) (log w - 1) + (log(2 pi) - 1) / 2 + series / w.
    x = _where(big, w, _scalar(float(_STIRLING[_p(dtype)]), w.hi))
    _, s = _stirling_series(x, 0)
    s = add(mul(s, x), _const(_half_log_2pi_m1(dtype), x.hi))
    main = mul(sub(x, _scalar(0.5, x.hi)), sub(lq, _scalar(1.0, x.hi)))
    return fence(_where(big, add(main, s), near))


def _digamma_right(w: Pair) -> Pair:
    """``digamma(w)`` for ``w > -1/2``."""
    dtype = w.hi.dtype
    big, up, z, q, dq = _recur(w, deriv=True)
    t = fence(_series(_taylor_at_2(dtype, 1), z, 0.5))
    r = div(dq, q)
    near = add(t, _where(up, neg(r), r))
    x = _where(big, w, _scalar(float(_STIRLING[_p(dtype)]), w.hi))
    r, s = _stirling_series(x, 1)
    far = sub(log(x), add(P(r.hi / 2, r.lo / 2), s))
    return fence(_where(big, far, near))


def _trigamma_right(v: Pair) -> Pair:
    """``trigamma(v)`` for ``v >= 1/2``: all terms positive, so none cancels."""
    dtype = v.hi.dtype
    top = _STIRLING[_p(dtype)]
    one, zero = _scalar(1.0, v.hi), P(jnp.zeros_like(v.hi))
    # num / den = sum of 1 / (v + i)**2 over the steps up to `top`.
    num, den, x = zero, one, v
    for i in range(top):
        use = x.hi < top
        f = _where(use, x, one)
        fs = split_bits(f.hi)
        f = _muladd(f, f, fs)
        fs = split_bits(f.hi)
        num = _muladd(num, f, fs, _where(use, den, zero))
        den = _muladd(den, f, fs)
        x = _where(use, add(x, one), x)
        if i % 4 == 0:
            num, den, x = fence(num), fence(den), fence(x)
    r, s = _stirling_series(x, 2)
    tail = mul(r, add(one, add(P(r.hi / 2, r.lo / 2), s)))
    return fence(add(div(num, den), tail))


def _reflect(a: Pair) -> tuple[Any, Any, Pair, Pair, Pair]:
    """``(left, pole, w, sin(pi w), cos(pi w))`` for the reflection formulas.

    `left` is ``a <= -1/2``, and ``w = -a`` there, else `a`. `pole` marks the
    negative integers. Non-finite `a` is replaced by 1.
    """
    dtype = a.hi.dtype
    x = _where(jnp.isfinite(a.hi), a, _scalar(1.0, a.hi))
    left = x.hi <= jnp.asarray(-0.5, dtype)
    w = fence(_where(left, neg(x), x))
    n = round_even(w)
    f = fence(sub(w, n))  # exact, and |f| <= 1/2
    pole = left & (f.hi == 0)
    down = f.hi < 0
    g = _where(down, neg(f), f)
    # sin and cos of pi g, from an angle of at most pi / 4.
    swap = g.hi > jnp.asarray(0.25, dtype)
    g = _where(swap, sub(_scalar(0.5, g.hi), g), g)
    pi = _pi_words(dtype)
    s, c = _sincos_reduced(fence(mul(g, _const(pi, g.hi))))
    s, c = _where(swap, c, s), _where(swap, s, c)
    # The common sign (-1)**n is left out: only ratios and |sin| are used.
    return left, pole, w, _where(down, neg(s), s), c


def _with(mask: Any, value: Any, out: Pair) -> Pair:
    """`out`, but the plain scalar `value` where `mask`."""
    return P(
        jnp.where(mask, jnp.asarray(value, out.hi.dtype), out.hi),
        jnp.where(mask, jnp.zeros_like(out.lo), out.lo),
    )


def gammaln(a: Pair) -> Pair:
    """``log|Gamma(a)|``.

    A few ``u**2`` relative for ``a > -1/2``, next to its zeros at 1 and 2 too.
    Below that ``-log(|a sin(pi a)| / pi) - gammaln(-a)`` (DLMF 5.5.3), whose
    error is a few ``u**2`` of the larger term: relative accuracy is lost
    next to the zeros between the negative integers.
    """
    left, pole, w, s, _ = _reflect(a)
    right = _gammaln_right(w)
    s = _where(s.hi < 0, neg(s), s)
    rpi = _words(_inv_pi(), a.hi.dtype, 2)
    refl = log(mul(mul(w, _where(left, s, _scalar(1.0, s.hi))), _const(rpi, s.hi)))
    out = _where(left, neg(add(refl, right)), right)
    out = _with(pole | jnp.isinf(a.hi), jnp.inf, out)
    return _with(jnp.isnan(a.hi), jnp.nan, out)


@functools.cache
def _inv_pi() -> str:
    with localcontext() as ctx:
        ctx.prec = 80
        return str(1 / (2 * Decimal(_PIO2)))


def digamma(a: Pair) -> Pair:
    """``digamma(a)``, the derivative of `gammaln`.

    A few ``u**2``, relative to the larger of the result and 1: relative
    accuracy is lost next to its zeros, at 1.4616... and between the negative
    integers. For ``a <= -1/2`` by reflection (DLMF 5.5.4). NaN at the negative
    integers, and an infinity of the sign opposite to that of a zero `a`.
    """
    left, pole, w, s, c = _reflect(a)
    right = _digamma_right(w)
    pi = _pi_words(a.hi.dtype)
    safe = _where(left & ~pole, s, _scalar(1.0, s.hi))
    cot = div(mul(c, _const(pi, c.hi)), safe)
    recip = div(_scalar(1.0, w.hi), _where(left, w, _scalar(1.0, w.hi)))
    out = _where(left, add(add(right, recip), cot), right)
    out = _with(pole | jnp.isnan(a.hi) | (a.hi == -jnp.inf), jnp.nan, out)
    out = _with(a.hi == jnp.inf, jnp.inf, out)
    zero = jnp.where(jnp.signbit(a.hi), jnp.inf, -jnp.inf)
    return _with(a.hi == 0, zero, out)


def trigamma(a: Pair) -> Pair:
    """``polygamma(1, a)``, the derivative of `digamma`: a few ``u**2`` relative.

    For ``a <= -1/2`` by reflection (DLMF 5.5.4, differentiated).
    """
    left, pole, w, s, _ = _reflect(a)
    one = _scalar(1.0, w.hi)
    right = _trigamma_right(add(w, one))  # of 1 + w: 1 / w**2 is added below
    r = div(one, _where(w.hi == 0, one, w))
    pi = _pi_words(a.hi.dtype)
    csc = div(_const(pi, s.hi), _where(left & ~pole, s, one))
    out = _where(left, sub(mul(csc, csc), right), add(mul(r, r), right))
    out = _with(pole | (a.hi == 0) | (a.hi == -jnp.inf), jnp.inf, out)
    out = _with(a.hi == jnp.inf, 0.0, out)
    return _with(jnp.isnan(a.hi), jnp.nan, out)
