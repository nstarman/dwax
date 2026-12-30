# Copyright (c) 2026, Nathaniel Starkman.
"""More elementary functions on ``(hi, lo)`` pairs, from those in `transcendental`.

- ``asin``, ``acos``, ``atan`` and ``atan2``: one correction of the
  component-precision angle, from its double-word sine and cosine.
- ``sinh``, ``cosh`` and ``tanh`` from ``exp`` or ``expm1``; ``asinh``,
  ``acosh`` and ``atanh`` from ``log1p``, arranged so that nothing cancels.
- ``cbrt`` and ``rsqrt``: one second-order correction of the
  component-precision root.
- ``rem`` and the roundings: `floor` and an exact reduction.

As there, they avoid component functions that a Pallas compiler lacks, so they
run unchanged inside kernels. Accuracy is a few ``u**2``.
"""

__all__ = (
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "cosh",
    "rem",
    "round_away",
    "round_even",
    "rsqrt",
    "sinh",
    "tanh",
)

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import lax

from . import ops
from .eft import fast_two_sum, two_prod
from .fence import fence
from .ops import P, Pair, _fixup, add, compare, div, mul, neg, sqrt, sub
from .transcendental import (
    _clamp_k,
    _expm1_parts,
    _exponent,
    _is_odd,
    _is_tiny,
    _ldexp,
    _log_of_1p,
    _p,
    _pow2,
    _reduce_pio2,
    _scalar,
    _sincos_reduced,
    _where,
    expm1,
    floor,
    log1p,
)


def _half_exps(a: Pair) -> tuple[Any, Pair, Pair, Pair]:
    """``(k, s, h, g)`` with ``exp(|a|) = 2**k (1 + s)``, ``h`` half of that,
    and ``g = exp(-|a|) / 2``.

    ``h`` overflows only where ``sinh`` and ``cosh`` do. Once ``k`` is large
    enough that ``g`` is below ``u**2 h``, it is just some such number.
    """  # noqa: D205
    dtype = a.hi.dtype
    k, s = _expm1_parts(_clamp_k(ops.abs(a)))
    v = add(s, _scalar(1.0, s.hi))
    k1 = jnp.minimum(k, jnp.asarray(_p(dtype) + 2, dtype))
    g = div(P(_pow2(-k1 - 1)), v)
    return k, s, _ldexp(v, k - 1), g


def _signed_inf(a: Pair, mask: Any) -> Any:
    """``a.hi * inf`` where `mask`, and `a.hi` elsewhere.

    An infinite slope where the result is not used would make `jax.grad` NaN:
    a `where` still sends that branch a cotangent of 0, and ``0 * inf`` is NaN.
    """
    return a.hi * jnp.where(mask, jnp.asarray(jnp.inf, a.hi.dtype), 1)


def _hyperbolic_fixup(out: Pair, h: Pair, limit: Any, a: Pair) -> Pair:
    """NaN where `a` is, and `limit` where ``h = exp(|a|) / 2`` overflowed."""
    naive = jnp.where(jnp.isfinite(h.hi), out.hi, limit)
    return _fixup(out, jnp.where(jnp.isnan(a.hi), a.hi, naive))


def cosh(a: Pair) -> Pair:
    """``cosh(a) = exp(|a|) / 2 + exp(-|a|) / 2``."""
    _, _, h, g = _half_exps(a)
    return _hyperbolic_fixup(add(h, g), h, jnp.asarray(jnp.inf, a.hi.dtype), a)


def sinh(a: Pair) -> Pair:
    """``sinh(a)``, accurate near zero.

    ``exp(|a|) / 2 - exp(-|a|) / 2`` where ``|a| > ln(2) / 2``. Below, where
    that would cancel, ``(s + s / (1 + s)) / 2`` with ``s = expm1(|a|)``: as
    ``exp(-|a|) / 2`` is ``g = 1 / (2 (1 + s))`` there, that is ``s / 2 + s g``.
    """
    k, s, h, g = _half_exps(a)
    near = k == 0
    half = jnp.asarray(0.5, a.hi.dtype)
    x = _where(near, P(half * s.hi, half * s.lo), h)
    y = _where(near, mul(s, g), neg(g))
    out = add(x, y)
    neg_a = a.hi < 0
    out = _where(_is_tiny(a), a, _where(neg_a, neg(out), out))
    out = _hyperbolic_fixup(out, h, _signed_inf(a, jnp.isfinite(h.hi) ^ True), a)
    # sinh(+-0) = +-0
    return _where(a.hi == 0, a, out)


def tanh(a: Pair) -> Pair:
    """``tanh(a) = -t / (2 + t)`` with ``t = expm1(-2 |a|)``: nothing cancels."""
    dtype = a.hi.dtype
    m = ops.abs(a)
    lim = jnp.asarray(float(_p(dtype) + 2), dtype)  # 1 to u**2 from there on
    m = _where(m.hi > lim, P(jnp.full_like(m.hi, lim)), m)
    t = expm1(P(-2 * m.hi, -2 * m.lo))
    out = div(neg(t), add(_scalar(2.0, t.hi), t))
    out = _where(a.hi < 0, neg(out), out)
    out = _where(_is_tiny(a), a, out)
    return _fixup(out, jnp.where(jnp.isnan(a.hi), a.hi, out.hi))


def _log1p_or_log2x(z: Pair, x: Pair, big: Any) -> Pair:
    """``log(1 + z)``, or ``log(2 x)`` where `big`, for ``z, x >= 0``."""
    small = ~big & (z.hi < jnp.asarray(0.5, z.hi.dtype))
    b = _where(big, x, add(_scalar(1.0, z.hi), z))
    return _log_of_1p(z, small, b, big.astype(z.hi.dtype))[0]


def asinh(a: Pair) -> Pair:
    """``asinh(a)``, odd and accurate near zero.

    ``log1p(x + x**2 / (1 + sqrt(1 + x**2)))`` with ``x = |a|``, and
    ``log(2 x)`` once ``1 / (4 x**2)`` is below ``u**2``.
    """
    one = _scalar(1.0, a.hi)
    x = ops.abs(a)
    big = x.hi > jnp.asarray(2.0 ** _p(a.hi.dtype), a.hi.dtype)
    m = _where(big, one, x)
    m2 = mul(m, m)
    z = add(m, div(m2, add(one, sqrt(add(one, m2)))))
    out = _log1p_or_log2x(fence(z), x, big)
    out = _where(_is_tiny(a), a, _where(a.hi < 0, neg(out), out))
    # Finite wherever `a` is, and otherwise `a` itself.
    return _fixup(out, jnp.where(jnp.isfinite(a.hi), out.hi, a.hi))


def acosh(a: Pair) -> Pair:
    """``acosh(a)``, accurate near 1.

    ``log1p(t + sqrt(t (t + 2)))`` with ``t = a - 1``, and ``log(2 a)`` for
    large `a`, as in `asinh`. NaN for ``a < 1``.
    """
    one = _scalar(1.0, a.hi)
    big = a.hi > jnp.asarray(2.0 ** _p(a.hi.dtype), a.hi.dtype)
    t = sub(_where(big, one, a), one)
    z = add(t, sqrt(mul(t, add(t, _scalar(2.0, a.hi)))))
    out = _log1p_or_log2x(fence(z), a, big)
    nan = jnp.asarray(jnp.nan, a.hi.dtype)
    naive = jnp.where(t.hi >= 0, out.hi, nan)
    return _fixup(out, jnp.where(jnp.isinf(a.hi) & big, a.hi, naive))


def atanh(a: Pair) -> Pair:
    """``atanh(a) = log1p(2 x / (1 - x)) / 2`` with ``x = |a|``, odd.

    ``1 - x`` is formed in double words, so a value just inside +-1 whose
    ``hi`` is +-1 is still finite. NaN for ``|a| > 1``.
    """
    dtype = a.hi.dtype
    x = ops.abs(a)
    d = sub(_scalar(1.0, a.hi), x)
    inside = d.hi > 0
    z = div(P(2 * x.hi, 2 * x.lo), _where(inside, d, _scalar(1.0, a.hi)))
    out = log1p(fence(z))
    half = jnp.asarray(0.5, dtype)
    out = P(half * out.hi, half * out.lo)
    neg_a = a.hi < 0
    out = _where(_is_tiny(a), a, _where(neg_a, neg(out), out))
    at_1 = d.hi == 0
    edge = jnp.where(at_1, _signed_inf(a, at_1), jnp.asarray(jnp.nan, dtype))
    return _fixup(out, jnp.where(inside, out.hi, edge))


def atan2(y: Pair, x: Pair) -> Pair:
    """Return the angle of the point ``(x, y)``, in ``[-pi, pi]``.

    One correction of the component-precision angle ``z0``, as in the QD
    library: ``z0 + atan(d)`` with ``d = (y cos z0 - x sin z0) /
    (x cos z0 + y sin z0)``. ``d`` is about ``u``, so ``atan(d) = d`` to
    ``u**2``, and the numerator cancels only down to errors of ``u**2`` times
    the angle. Signed zeros, infinities and NaN are as for `jax.numpy.arctan2`,
    with the multiples of ``pi/4`` they give in double-word precision.
    """
    dtype = x.hi.dtype
    # An infinite point has the angle of the corner or axis it lies towards.
    inf = jnp.isinf(x.hi) | jnp.isinf(y.hi)

    def direction(v: Pair) -> Pair:
        unit = jnp.copysign(jnp.isinf(v.hi).astype(dtype), v.hi)
        return _where(inf, P(jnp.where(jnp.isnan(v.hi), v.hi, unit)), v)

    x, y = direction(x), direction(y)
    # (+-0, +-0) has the angle of (+-1, +-0).
    origin = (x.hi == 0) & (y.hi == 0)
    x = _where(origin, P(jnp.copysign(1, x.hi).astype(dtype)), x)
    # Scale the point to a radius near 1.
    e = -_exponent(jnp.maximum(jnp.abs(x.hi), jnp.abs(y.hi)))
    x, y = fence(_ldexp(x, e)), fence(_ldexp(y, e))
    z0 = jnp.arctan2(y.hi, x.hi)
    k, r = _reduce_pio2(P(jnp.where(jnp.isnan(z0), 0, z0)))
    s, c = _sincos_reduced(r)
    odd, flip = jnp.remainder(k, 2) == 1, jnp.remainder(k, 4) >= 2
    s, c = _where(odd, c, s), _where(odd, neg(s), c)
    s, c = _where(flip, neg(s), s), _where(flip, neg(c), c)
    num, den = sub(mul(y, c), mul(x, s)), add(mul(x, c), mul(y, s))
    # A tiny angle is y / x.
    tol = jnp.asarray(2.0 ** (-_p(dtype) - 1), dtype)
    near = (x.hi > 0) & (jnp.abs(y.hi) < tol * x.hi)
    d = div(fence(_where(near, y, num)), fence(_where(near, x, den)))
    return _fixup(add(P(jnp.where(near, 0, z0)), d), z0)


def atan(a: Pair) -> Pair:
    """``atan(a)``, from `atan2`."""
    return atan2(a, _scalar(1.0, a.hi))


def _cofunction(a: Pair) -> Pair:
    """``sqrt(1 - a**2)`` as ``sqrt((1 - a) (1 + a))``; NaN for ``|a| > 1``."""
    one = _scalar(1.0, a.hi)
    return fence(sqrt(mul(sub(one, a), add(one, a))))


def asin(a: Pair) -> Pair:
    """``asin(a) = atan2(a, sqrt(1 - a**2))``. NaN for ``|a| > 1``."""
    return atan2(a, _cofunction(a))


def acos(a: Pair) -> Pair:
    """``acos(a) = atan2(sqrt(1 - a**2), a)``, accurate near 1.

    NaN for ``|a| > 1``.
    """
    return atan2(_cofunction(a), a)


def cbrt(a: Pair) -> Pair:
    """``cbrt(a)``: a second-order correction of the component-precision root.

    The exponent is taken out in multiples of 3 first, so the residual
    ``a - y**3`` neither overflows nor loses its low word to underflow.
    """
    ok = jnp.isfinite(a.hi) & (a.hi != 0)
    m = _where(ok, ops.abs(a), _scalar(1.0, a.hi))
    k = jnp.floor(_exponent(m.hi) / 3)
    m = _ldexp(m, -3 * k)
    y = jnp.exp(jnp.log(m.hi) / 3)  # Mosaic has no `cbrt`; m is of order 1
    y2 = P(*two_prod(y, y))
    # a = (y + d)**3, d = r / (3 y**2) - r**2 / (9 y**5) + ...
    d = sub(m, mul(y2, P(y))).hi / (3 * y2.hi)
    out = _ldexp(P(*fast_two_sum(y, d - d * d / y)), k)
    # +-0, +-inf and NaN are their own cube roots.
    return _where(ok, _where(a.hi < 0, neg(out), out), P(a.hi))


def rsqrt(a: Pair) -> Pair:
    """``1 / sqrt(a)``: a second-order correction of the component value."""
    dtype = a.hi.dtype
    naive = lax.rsqrt(a.hi)
    ok = jnp.isfinite(naive) & (naive != 0)
    m = _where(ok, a, _scalar(1.0, a.hi))
    y = 1 / jnp.sqrt(m.hi)
    # a y**2 = 1 - h, so 1 / sqrt(a) = y (1 + h / 2 + 3 h**2 / 8 + ...).
    h = sub(_scalar(1.0, y), mul(mul(m, P(y)), P(y))).hi
    half, c = jnp.asarray(0.5, dtype), jnp.asarray(0.375, dtype)
    out = P(*fast_two_sum(y, y * (h * (half + c * h))))
    return _where(ok, out, P(naive))


def _round(a: Pair, ties: Callable[[Pair], Any]) -> Pair:
    """Round to nearest, up by `ties` (given the floor) where halfway (exact)."""
    n = floor(a)
    rest = sub(sub(a, n), _scalar(0.5, a.hi))
    up = (rest.hi > 0) | ((rest.hi == 0) & ties(n))
    out = add(n, P(up.astype(a.hi.dtype)))
    # A zero takes the sign of `a`; inf and NaN stay. (Triton has no `round`.)
    naive = jnp.where(out.hi == 0, a.hi * jnp.zeros_like(a.hi), out.hi)
    return _fixup(out, jnp.where(jnp.isfinite(a.hi), naive, a.hi))


def round_even(a: Pair) -> Pair:
    """Round to the nearest integer, halves to even, as `jax.numpy.round`."""
    return _round(a, _is_odd)


def round_away(a: Pair) -> Pair:
    """Round to the nearest integer, halves away from zero."""
    return _round(a, lambda _: a.hi > 0)


def rem(a: Pair, b: Pair) -> Pair:
    """Return ``a - b trunc(a / b)``, with the sign of `a` (C's ``fmod``).

    The quotient is one component word, exact while ``|a / b| < 2**(p - 2)``;
    beyond that the result is the plain component-precision value. The error
    is a few ``u**2 |b|``.
    """
    dtype = a.hi.dtype
    naive = lax.rem(a.hi, b.hi)
    x, y = ops.abs(a), ops.abs(b)
    limit = jnp.asarray(2.0 ** (_p(dtype) - 2), dtype)
    q = x.hi / y.hi
    far = ~(q < limit)
    q = jnp.floor(jnp.where(far, 0, q))
    y0 = _where(jnp.isinf(y.hi), P(jnp.zeros_like(y.hi)), y)  # q = 0: a itself
    r = sub(sub(x, P(*two_prod(q, y0.hi))), P(*two_prod(q, y0.lo)))
    # q, from the rounded quotient, is off by at most 1.
    under, over = r.hi < 0, compare("ge", r, y)
    zero = P(jnp.zeros_like(y.hi))
    r = add(r, _where(under, y, _where(over, neg(y), zero)))
    r = _where(a.hi < 0, neg(r), r)
    return _fixup(_where(far, P(naive), r), naive)
