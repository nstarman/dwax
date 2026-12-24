# Copyright (c) 2026, Nathaniel Starkman.
"""erfinv, gammaln, digamma and their derivatives."""

import decimal
import functools
import math
from decimal import Decimal
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from jax.scipy.special import digamma, erfinv, gammaln, polygamma

from dwax import DoubleWord, pair
from dwax._src import special
from dwax._src.ops import Pair

from .conftest import max_rel_err, random_dw, to_dec
from .test_transcendental import _erf_erfc, _pi, _sin_cos

PREC = 80
SHIFT = 60  # where the references use Stirling's series: well past dwax's own


@functools.cache
def _bernoulli() -> list[Decimal]:
    b = [Fraction(1)]
    for m in range(1, 71):
        b.append(-sum(math.comb(m + 1, k) * b[k] for k in range(m)) / Fraction(m + 1))
    return [Decimal(v.numerator) / v.denominator for v in b[2::2]]


def _ref(f):
    """`f` on each element, at 80 digits."""

    def each(d):
        with decimal.localcontext() as ctx:
            ctx.prec = PREC
            return +f(+d)

    return lambda x: np.vectorize(each, otypes=[object])(to_dec(x))


def _shift(x):
    """The arguments that step `x` up to `SHIFT`, and where they end."""
    n = max(0, math.ceil(SHIFT - x))
    return [x + i for i in range(n)], x + n


def _gammaln(x):
    steps, y = _shift(x)
    s = (y - Decimal("0.5")) * y.ln() - y + (2 * _pi(PREC)).ln() / 2
    for k, b in enumerate(_bernoulli(), 1):
        s += b / (2 * k * (2 * k - 1) * y ** (2 * k - 1))
    return s - math.prod(steps, start=Decimal(1)).copy_abs().ln()


def _digamma(x):
    steps, y = _shift(x)
    s = y.ln() - 1 / (2 * y)
    s -= sum(b / (2 * k * y ** (2 * k)) for k, b in enumerate(_bernoulli(), 1))
    return s - sum(1 / v for v in steps)


def _trigamma(x):
    steps, y = _shift(x)
    s = 1 / y + 1 / (2 * y * y)
    s += sum(b / y ** (2 * k + 1) for k, b in enumerate(_bernoulli(), 1))
    return s + sum(1 / (v * v) for v in steps)


def _u2(dtype):
    return float(jnp.finfo(dtype).eps / 2) ** 2


def _abs_err(got, ref):
    """Largest error relative to the larger of the reference and 1."""
    pairs = zip(to_dec(got).ravel(), ref, strict=True)
    return max(float(abs(g - r) / max(abs(r), 1)) for g, r in pairs)


def _join(*xs):
    return DoubleWord(
        jnp.concatenate([x.hi for x in xs]), jnp.concatenate([x.lo for x in xs])
    )


# ---------------------------------------------------------------------------
# Gamma functions


def _slope_of_digamma(x):
    # `polygamma(1, x)`, with the constant order that JAX's rule gives it.
    return jax.jvp(digamma, (x,), (jnp.ones_like(x),))[1]


CASES = {
    "gammaln": (gammaln, _gammaln),
    "digamma": (digamma, _digamma),
    "trigamma": (_slope_of_digamma, _trigamma),
}


@pytest.mark.parametrize("name", list(CASES))
def test_gamma_accuracy(dtype, name):
    f, ref = CASES[name]
    rng = np.random.default_rng(50)
    # Below 1, the recurrence, Stirling's series, and between -1/2 and 0.
    ranges = [(1e-6, 1e-3), (0.01, 2.5), (2.5, 20.0), (20.0, 1e4), (-0.49, -0.01)]
    x = _join(*(random_dw(rng, 60, dtype, lo, hi) for lo, hi in ranges))
    want = _ref(ref)(x)
    # digamma has a zero at 1.46...
    err = _abs_err if name == "digamma" else max_rel_err
    assert err(jax.jit(quax.quaxify(f))(x), want) < 12 * _u2(dtype)
    if name != "trigamma":
        got = getattr(pair, name)(Pair(x.hi, x.lo))
        assert err(DoubleWord(*got), want) < 12 * _u2(dtype)


@pytest.mark.parametrize("name", list(CASES))
def test_gamma_reflection(dtype, name):
    f, ref = CASES[name]
    x = random_dw(np.random.default_rng(51), 100, dtype, -20.0, -0.5)
    # Next to a pole the condition number is large, but `x` itself is exact.
    got = jax.jit(quax.quaxify(f))(x)
    assert _abs_err(got, _ref(ref)(x)) < 25 * _u2(dtype)


@pytest.mark.parametrize("zero", [1.0, 2.0])
def test_gammaln_near_its_zeros(dtype, zero):
    d = np.geomspace(1e-6, 0.3, 40)
    x = DoubleWord.from_numpy(np.concatenate([zero - d, zero + d]), dtype)
    got = jax.jit(quax.quaxify(gammaln))(x)
    assert max_rel_err(got, _ref(_gammaln)(x)) < 12 * _u2(dtype)
    # A distance from the zero that only `lo` holds: slope psi(zero).
    eps = float(jnp.finfo(dtype).eps) ** 2
    x = DoubleWord(jnp.full(2, zero, dtype), jnp.asarray([0, eps], dtype))
    out = quax.quaxify(gammaln)(x)
    assert out.hi[0] == 0
    slope = float(_digamma(Decimal(zero)))
    assert float(out.hi[1]) == pytest.approx(slope * eps, rel=1e-6)


def test_gamma_special_values(dtype):
    inf, nan = math.inf, math.nan
    x = DoubleWord(jnp.asarray([inf, -inf, nan, 0.0, -0.0, -1.0, -30.0], dtype))
    want = {
        "gammaln": [inf, inf, nan, inf, inf, inf, inf],
        "digamma": [inf, nan, nan, -inf, inf, nan, nan],
        "trigamma": [0.0, inf, nan, inf, inf, inf, inf],
    }
    for name, (f, _) in CASES.items():
        got = jax.jit(quax.quaxify(f))(x)
        np.testing.assert_array_equal(np.asarray(got.hi), want[name], err_msg=name)
        np.testing.assert_array_equal(np.asarray(got.lo), 0)


def test_gammaln_pole_is_decided_by_lo(dtype):
    # hi is the integer -3, but the value is not.
    eps = float(jnp.finfo(dtype).eps)
    x = DoubleWord(jnp.full(2, -3.0, dtype), jnp.asarray([eps / 4, 0], dtype))
    got = quax.quaxify(gammaln)(x)
    assert np.isinf(float(got.hi[1]))
    assert float(got.hi[0]) == pytest.approx(-math.log(6 * eps / 4), rel=1e-6)


def test_gammaln_overflow():
    x = DoubleWord(jnp.asarray([1e36, 3e38], jnp.float32))
    got = quax.quaxify(gammaln)(x)
    assert float(got.hi[0]) == pytest.approx(math.lgamma(float(x.hi[0])), rel=1e-6)
    assert np.isinf(float(got.hi[1]))


@pytest.mark.parametrize("name", ["gammaln", "digamma"])
def test_gamma_derivatives(dtype, name):
    f = CASES[name][0]
    deriv = {"gammaln": _digamma, "digamma": _trigamma}[name]
    rng = np.random.default_rng(52)
    x = _join(
        random_dw(rng, 12, dtype, 0.1, 30.0), random_dw(rng, 12, dtype, -9.0, 0.0)
    )
    ref = _ref(deriv)(x)

    def total(x):
        return jnp.sum(f(x))

    outside = jax.jit(jax.grad(lambda x: quax.quaxify(total)(x).hi))(x)
    inside = jax.jit(quax.quaxify(jax.grad(total)))(x)
    for g in (outside, inside):
        assert isinstance(g, DoubleWord)
        assert _abs_err(g, ref) < 40 * _u2(dtype)


def test_gammaln_second_derivative(dtype):
    x = random_dw(np.random.default_rng(53), 12, dtype, 0.1, 30.0)

    def total(x):
        return jnp.sum(gammaln(x))

    def slope(x):
        return jnp.sum(jax.grad(total)(x))

    inside = quax.quaxify(jax.grad(slope))(x)
    mixed = jax.grad(lambda x: quax.quaxify(slope)(x).hi)(x)
    for g in (inside, mixed):
        assert max_rel_err(g, _ref(_trigamma)(x)) < 40 * _u2(dtype)


def test_polygamma_beyond_the_first_raises():
    x = DoubleWord(jnp.ones(2, jnp.float32))
    with pytest.raises(NotImplementedError, match="constant m of 0 or 1"):
        quax.quaxify(lambda x: polygamma(2, x))(x)
    with pytest.raises(NotImplementedError, match="derivatives of polygamma"):
        jax.grad(lambda x: quax.quaxify(lambda x: polygamma(1, x).sum())(x).hi)(x)
    got = quax.quaxify(lambda x: polygamma(0, x))(x)
    assert max_rel_err(got, _ref(_digamma)(x)) < 12 * _u2(jnp.float32)


# ---------------------------------------------------------------------------
# erfinv


def _erfinv_err(y, x):
    """Relative error of `y` as ``erf**-1(x)``, from the residual ``erf(y) - x``."""
    worst = 0.0
    for dy, dx in zip(to_dec(y), to_dec(x), strict=True):
        with decimal.localcontext() as ctx:
            ctx.prec = PREC
            a, b = abs(dy), abs(dx)
            assert (dy > 0) == (dx > 0)
            erf, erfc = _erf_erfc(a)
            resid = erf - b if b < Decimal("0.5") else (1 - b) - erfc
            slope = 2 / _pi(PREC).sqrt() * (-a * a).exp()
            worst = max(worst, float(abs(resid / slope / a)))
    return worst


def test_erfinv_accuracy(dtype):
    rng = np.random.default_rng(54)
    ranges = [(-0.999, 0.999), (1e-6, 1e-3), (-0.51, -0.49), (0.99, 0.999999)]
    x = _join(*(random_dw(rng, 60, dtype, lo, hi) for lo, hi in ranges))
    assert _erfinv_err(jax.jit(quax.quaxify(erfinv))(x), x) < 8 * _u2(dtype)
    y = pair.erfinv(Pair(x.hi, x.lo))
    assert _erfinv_err(DoubleWord(*y), x) < 8 * _u2(dtype)


def test_erfinv_sees_lo_next_to_one(dtype):
    # hi = 1, and 1 - x is all in lo.
    small = {jnp.float32: 1e-20, jnp.float64: 1e-25}[dtype]
    gap = [float(jnp.finfo(dtype).eps) / 8, small, 0.0, -small]
    x = DoubleWord(jnp.ones(4, dtype), -jnp.asarray(gap, dtype))
    y = jax.jit(quax.quaxify(erfinv))(x)
    inner = quax.quaxify(lambda v: v[:2])
    assert _erfinv_err(inner(y), inner(x)) < 8 * _u2(dtype)
    assert np.isposinf(float(y.hi[2]))
    assert np.isnan(float(y.hi[3]))
    np.testing.assert_array_equal(np.asarray(y.lo[2:]), 0)
    flipped = quax.quaxify(lambda v: erfinv(-v))(x)
    np.testing.assert_array_equal(np.asarray(flipped.hi), -np.asarray(y.hi))


def test_erfinv_special_values(dtype):
    x = jnp.asarray([1.0, -1.0, 1.5, -2.0, math.inf, math.nan, 0.0, -0.0], dtype)
    y = quax.quaxify(erfinv)(DoubleWord(x))
    np.testing.assert_array_equal(np.asarray(y.hi), np.asarray(erfinv(x)))
    zeros = np.asarray(y.hi)[-2:]
    np.testing.assert_array_equal(np.signbit(zeros), [False, True])
    np.testing.assert_array_equal(np.asarray(y.lo), 0)


def test_erfinv_derivative(dtype):
    x = random_dw(np.random.default_rng(55), 16, dtype, -0.99, 0.99)
    y = to_dec(quax.quaxify(erfinv)(x))
    with decimal.localcontext() as ctx:
        ctx.prec = PREC
        ref = [_pi(PREC).sqrt() / 2 * (d * d).exp() for d in y]

    def total(x):
        return jnp.sum(erfinv(x))

    outside = jax.jit(jax.grad(lambda x: quax.quaxify(total)(x).hi))(x)
    assert max_rel_err(outside, ref) < 40 * _u2(dtype)
    # JAX's own rule multiplies by sqrt(pi) / 2 rounded to one component.
    inside = jax.jit(quax.quaxify(jax.grad(total)))(x)
    assert isinstance(inside, DoubleWord)
    assert max_rel_err(inside, ref) < 2 * float(jnp.finfo(dtype).eps)


# ---------------------------------------------------------------------------


@pytest.mark.parametrize("half", [jnp.float16, jnp.bfloat16])
def test_half_precision_components(half):
    x = DoubleWord(jnp.asarray(np.linspace(0.3, 0.9, 16), half))
    tol = 64 * _u2(half)
    y = jax.jit(quax.quaxify(erfinv))(x)
    assert y.component_dtype == half
    assert _erfinv_err(y, x) < tol
    x = DoubleWord(jnp.asarray([-2.6, -1.4, -0.7, *np.linspace(0.25, 12, 48)], half))
    for f, ref in CASES.values():
        y = jax.jit(quax.quaxify(f))(x)
        assert y.component_dtype == half
        assert _abs_err(y, _ref(ref)(x)) < tol


@pytest.mark.parametrize("half", [jnp.float16, jnp.bfloat16])
def test_half_precision_erf_keeps_its_components(half):
    # With `ml_dtypes` 0.5, a constant used to turn bfloat16 into float32.
    x = DoubleWord(jnp.asarray([0.25, 1.0, 2.0], half))
    for f in (jax.scipy.special.erf, jax.scipy.special.erfc):
        assert quax.quaxify(f)(x).component_dtype == half


# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "limit"),
    [("erfinv", 8000), ("gammaln", 12500), ("digamma", 11000), ("trigamma", 8500)],
)
def test_functions_stay_small(name, limit):
    # As `test_series_stay_small`: compile time follows the operation count.
    x = Pair(jnp.ones(3, jnp.float32), jnp.zeros(3, jnp.float32))
    hlo = jax.jit(getattr(special, name)).lower(x).as_text()
    assert hlo.count("stablehlo.") < limit


def test_references():
    # Known values, so that the references do not only agree with dwax.
    half, tol = Decimal("0.5"), Decimal("1e-30")
    with decimal.localcontext() as ctx:
        ctx.prec = PREC
        pi = _pi(PREC)
        assert abs(_gammaln(half) - pi.ln() / 2) < tol
        assert abs(_trigamma(half) - pi * pi / 2) < tol
        assert abs(_digamma(half) - _digamma(Decimal(1)) + 2 * Decimal(2).ln()) < tol
        x = Decimal("-2.3")  # DLMF 5.5.4
        s, c = _sin_cos(pi * x)
        assert abs(_digamma(1 - x) - _digamma(x) - pi * c / s) < tol
